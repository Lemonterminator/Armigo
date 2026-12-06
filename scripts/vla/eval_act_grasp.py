"""ACT grasp vs scripted grasp: the first grasp + lift of v3 cases under realistic sensing (agent/act_grasp.py).

Both arms run ``prepare`` then the twin's grasp skill on the same cases (cameras ``drift``, bowls from the oracle:
the comparison is about the grasp only). ``--ckpt`` adds the student arm through a spawned policy server (GPU, the
LeRobot CUDA environment); without it only the scripted arm runs (CPU). Writes ``<out>/<arm>/results.jsonl`` and
``<out>/summary.json``.

	PYTHONPATH=src python scripts/vla/eval_act_grasp.py --seed0 3001201 --n 60 --out C:/scratch/reverse-act/eval \
		[--ckpt C:/scratch/reverse-act/train-01/best]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
	sys.path.insert(0, str(ROOT / "src"))


# One Isaac server per sim process. GPU PhysX: the servers time-slice the GPU, so 3 already saturate it (4 servers:
# 248 ms per control frame against 54 ms for one alone). CPU PhysX: ~10 ms per frame and the GPU only renders; the
# servers take ~6-7 GB of RAM each, so RAM caps them (scripts/isaac/profile_grasp_trial.py, profile REPORT.md).
MAX_ISAAC_WORKERS = {"gpu": 3, "cpu": 6}
DEFAULT_STUDENT_WORKERS = 4  # the student arm shares one policy server and the GPU: historically capped at 4
MAX_STUDENT_WORKERS = 12


def make_case(seed: int, split: str = "train", cameras: str = "drift") -> list:
	return [seed, bool(seed % 2), seed % 6, {"scene": "v3", "split": split, "cameras": cameras, "oracle": "bowls"}]


def _cell_factory(engine: str, out: Path, physics: tuple = (1.0, 1.0)):
	"""The cell of ``engine``: None (plain MuJoCo) or the Isaac mirror on this process's own bridge server (logs under
	``out/isaac-logs``); ``physics`` = (mass_scale, friction_scale[, contact_dr_preset]) perturbs it, the same way on both engines
	(the contact DR preset, see mujoco_cell/contact_dr.py, is MuJoCo only; default "off")."""
	base = None
	if engine == "isaac":
		from digital_twin_armigo.isaac_bridge.mirror import mirror_cell_factory

		base = mirror_cell_factory(log_dir=out / "isaac-logs" / f"pid{os.getpid()}")
	mass_scale, friction_scale, *rest = physics
	dr_preset = rest[0] if rest else "off"
	if dr_preset != "off":
		if engine != "mujoco":
			raise ValueError("--contact-dr is a MuJoCo option")
		from functools import partial

		from digital_twin_armigo.mujoco_cell.contact_dr import PRESETS, ContactDRFactory

		return partial(ContactDRFactory(PRESETS[dr_preset]), mass_scale=mass_scale, friction_scale=friction_scale)
	if mass_scale == 1.0 and friction_scale == 1.0:
		return base
	from functools import partial

	from digital_twin_armigo.mujoco_cell import Cell

	return partial(base or Cell, mass_scale=mass_scale, friction_scale=friction_scale)


def _scripted(args: tuple) -> dict:
	seed, case_args, out, overrides, ring, localise, vlm_url, drift_alarm, engine, physics, executor = args
	if engine == "mujoco":
		os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU arm; the Isaac server (a child process) needs the GPU
	from digital_twin_armigo.agent.act_grasp import grasp_trial

	llm = None
	if vlm_url:
		from digital_twin_armigo.agent.llm import OpenAICompatLLM

		llm = OpenAICompatLLM(vlm_url, max_tokens=32, timeout_s=60, retries=1)
	try:
		return grasp_trial(
			make_case(seed, *case_args),
			out / f"case-{seed}",
			expert_overrides=overrides,
			ring_localise=ring,
			localise=localise,
			perception_llm=llm,
			drift_alarm=drift_alarm,
			cell_factory=_cell_factory(engine, out, physics),
			executor=executor,
		)
	except Exception as e:  # noqa: BLE001 - a crashed trial is a reported failure
		return {"case": make_case(seed, *case_args), "lifted": False, "error": f"crash:{type(e).__name__}:{e}"}


def _student(args: tuple) -> dict:
	from digital_twin_armigo.agent.act_grasp import CloseBeforeDoneGuard, grasp_trial
	from digital_twin_armigo.vla.client_policy import ChunkClientPolicy, RemoteChunkPredictor

	(seed, case_args, out, url, policy_kw, guard, ring, localise, vlm_url, drift_alarm, prior_source, engine, physics,
	 prior_offset, executor) = args  # fmt: skip
	llm = None
	if vlm_url:
		from digital_twin_armigo.agent.llm import OpenAICompatLLM

		llm = OpenAICompatLLM(vlm_url, max_tokens=32, timeout_s=60, retries=1)
	with RemoteChunkPredictor(url, timeout_s=30.0) as predictor:
		policy = ChunkClientPolicy(predictor, **policy_kw)
		if guard:
			policy = CloseBeforeDoneGuard(policy)
		try:
			r = grasp_trial(
				make_case(seed, *case_args),
				out / f"case-{seed}",
				policy=policy,
				ring_localise=ring,
				localise=localise,
				perception_llm=llm,
				drift_alarm=drift_alarm,
				prior_source=prior_source,
				cell_factory=_cell_factory(engine, out, physics),
				prior_offset_mm=prior_offset[0],
				prior_yaw_offset_deg=prior_offset[1],
				executor=executor,
			)
			r["done_overrides"] = getattr(policy, "overrides", 0)
			return r
		except Exception as e:  # noqa: BLE001
			return {"case": make_case(seed, *case_args), "lifted": False, "error": f"crash:{type(e).__name__}:{e}"}
		finally:
			policy.close()


def summarize(rows: list[dict]) -> dict:
	n = len(rows)
	ok = sum(r["lifted"] for r in rows)
	first = sum(r["lifted"] and not r.get("grasp_retries") for r in rows)
	fails = Counter(str(r.get("aborted") or r.get("error")) for r in rows if not r["lifted"])
	out = {"n": n, "lifted": ok, "rate": ok / n if n else None, "lifted_first_attempt": first, "failures": dict(fails)}
	errs = sorted(
		r["grasp_prior"]["error_xy_mm"] for r in rows if (r.get("grasp_prior") or {}).get("error_xy_mm") is not None
	)
	if errs:
		out["prior_error_xy_mm"] = {
			"n": len(errs),
			"median": errs[len(errs) // 2],
			"p90": errs[min(len(errs) - 1, int(0.9 * len(errs)))],
			"max": errs[-1],
		}
	cen = [r["centering"] for r in rows if (r.get("centering") or {}).get("closed")]
	if cen:  # jaw-centring at the first closing frame (agent/grasp_probe.py), truth, mm
		offs = sorted(c["offset_mm"] for c in cen)
		out["centering_offset_mm"] = {
			"n": len(offs),
			"median": offs[len(offs) // 2],
			"p90": offs[min(len(offs) - 1, int(0.9 * len(offs)))],
			"max": offs[-1],
			"frac_gt3": sum(o > 3 for o in offs) / len(offs),
			"frac_gt5": sum(o > 5 for o in offs) / len(offs),
		}
		for key in ("eff_offset_mm", "across_mm"):
			vals = sorted(abs(c[key]) for c in cen if key in c)
			if vals:
				out[f"centering_{key}"] = {"median": vals[len(vals) // 2], "p90": vals[min(len(vals) - 1, int(0.9 * len(vals)))], "frac_gt3": sum(v > 3 for v in vals) / len(vals), "frac_gt5": sum(v > 5 for v in vals) / len(vals)}
		peaks = sorted(c["pre_close_peak_n"] for c in (r["centering"] for r in rows if r.get("centering")))
		out["pre_close_peak_n"] = {"median": peaks[len(peaks) // 2], "p90": peaks[min(len(peaks) - 1, int(0.9 * len(peaks)))]}
	hand = [r.get("handoff") or {} for r in rows]
	if any(hand):  # first stable hand-off (agent/handoff.py), frames from the grasp-segment start
		ok = sorted(h["handoff"] for h in hand if h.get("stable_handoff"))
		out["handoff"] = {
			"version": next(h["version"] for h in hand if h),
			"stable": len(ok),
			"within_150": sum(f <= 150 for f in ok),
			"false_held": sum(bool(h.get("false_held")) for h in hand),
			"median": ok[len(ok) // 2] if ok else None,
			"p95": ok[min(len(ok) - 1, int(0.95 * len(ok)))] if ok else None,
		}
	return out


def main(argv: list[str] | None = None) -> int:
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("--out", type=Path, required=True)
	ap.add_argument("--seed0", type=int, default=3001201)
	ap.add_argument("--n", type=int, default=60)
	ap.add_argument(
		"--seeds",
		default=None,
		help="comma-separated explicit seeds (overrides --seed0/--n), e.g. the seeds that failed in an earlier run",
	)
	ap.add_argument("--split", default="train")
	ap.add_argument(
		"--cameras",
		default="drift",
		help="case cameras: drift (calibrated on the nominal rig, then moved) or jitter_extrinsic (recal: moved, then calibrated)",
	)
	ap.add_argument("--workers", type=int, default=8)
	ap.add_argument("--ckpt", type=Path, default=None, help="student checkpoint: adds the ACT arm")
	ap.add_argument(
		"--precision",
		choices=("bf16", "fp32"),
		default="bf16",
		help="student server inference precision: bf16 autocast (default, G0 numerics) or fp32 (the GRPO learner's)",
	)
	ap.add_argument(
		"--student-workers",
		type=int,
		default=None,
		help=f"sim processes of the student arm (default min(--workers, {DEFAULT_STUDENT_WORKERS}); up to {MAX_STUDENT_WORKERS})",
	)
	ap.add_argument(
		"--engine",
		choices=("mujoco", "isaac"),
		default="mujoco",
		help="physics + rendering: MuJoCo, or Isaac PhysX + RTX through the bridge (one server per sim process)",
	)
	ap.add_argument(
		"--isaac-physics",
		choices=("gpu", "cpu"),
		default="gpu",
		help=f"Isaac PhysX device: gpu (default) or cpu (~9x faster per trial; arms tagged -isaaccpu); workers capped at "
		f"{MAX_ISAAC_WORKERS}",
	)
	ap.add_argument(
		"--contact-dr",
		choices=("off", "wide", "hard"),
		default="off",
		help="MuJoCo contact / gripper domain randomisation preset (mujoco_cell/contact_dr.py); sampled per layout; "
		"off (default) leaves the cell unchanged",
	)
	ap.add_argument("--mass-scale", type=float, default=1.0, help="brick mass perturbation (both arms, both engines)")
	ap.add_argument(
		"--friction-scale",
		type=float,
		default=1.0,
		help="friction perturbation of every contact surface: pads, table, plates, brick (both arms, both engines)",
	)
	ap.add_argument(
		"--prior-offset-mm", type=float, default=0.0, help="student arm: add this xy offset to a valid grasp prior"
	)
	ap.add_argument(
		"--prior-yaw-offset-deg", type=float, default=0.0, help="student arm: add this yaw offset to a valid prior"
	)
	ap.add_argument(
		"--executor",
		choices=("legacy", "public"),
		default="legacy",
		help="segment executor (agent/handoff.py): legacy (policy end head + clamp wait) or public (event cuts, hand-off "
		"budget, policy-fault recovery); arms tagged -pub",
	)
	ap.add_argument(
		"--approach-scale",
		type=float,
		default=1.0,
		help="scripted arm: scale the free-space approach durations (hover move, descent to pre-grasp) by this; the "
		"near-contact final descent, servo, close, clamp and lift are unchanged; arm tagged -as<scale>",
	)
	ap.add_argument("--skip-scripted", action="store_true")
	ap.add_argument("--replan-interval", type=int, default=None)
	ap.add_argument("--temporal-ensemble", type=float, default=None)
	ap.add_argument("--guard", action="store_true", help="ignore a grasp end-step before the gripper closes")
	ap.add_argument(
		"--descend-close-ratio",
		type=float,
		default=None,
		help="scripted arm: close the jaws while descending to this x the believed brick width (ExpertParams)",
	)
	ap.add_argument(
		"--ring", action="store_true", help="re-localise the brick from a ring of wrist views before the grasp"
	)
	ap.add_argument(
		"--localise",
		choices=("top", "vote"),
		default="top",
		help="vote: the localize node (shape rule + VLM, wrist confirmation, ring, pin) after prepare (scripted arm)",
	)
	ap.add_argument("--vlm-url", default=None, help="OpenAI-compatible VLM for --localise vote (none: shape rule only)")
	ap.add_argument(
		"--drift-alarm", action="store_true", help="recalibrate once on drift during vote localisation (both arms)"
	)
	ap.add_argument(
		"--prior-source",
		choices=("perceived", "truth", "none"),
		default="perceived",
		help="grasp prior for a checkpoint that takes one: the controller's estimate, simulator truth, or none",
	)
	a = ap.parse_args(argv)
	if a.student_workers is not None and not 1 <= a.student_workers <= MAX_STUDENT_WORKERS:
		ap.error(f"--student-workers must be 1..{MAX_STUDENT_WORKERS}")
	student_workers = a.student_workers or min(a.workers, DEFAULT_STUDENT_WORKERS)
	workers = a.workers
	if a.engine == "isaac":
		cap = MAX_ISAAC_WORKERS[a.isaac_physics]
		workers, student_workers = min(workers, cap), min(student_workers, cap)
		if a.isaac_physics == "cpu":  # the bridge servers the workers spawn inherit it
			os.environ["ARMIGO_ISAAC_PHYSICS_DEVICE"] = "cpu"
	engine_tag = ("-isaaccpu" if a.isaac_physics == "cpu" else "-isaac") if a.engine == "isaac" else ""
	physics = (a.mass_scale, a.friction_scale, a.contact_dr)
	if a.contact_dr != "off" and a.engine != "mujoco":
		ap.error("--contact-dr is a MuJoCo option")
	engine_tag += (f"-dr{a.contact_dr}" if a.contact_dr != "off" else "") + (f"-m{a.mass_scale:g}" if a.mass_scale != 1.0 else "") + (
		f"-f{a.friction_scale:g}" if a.friction_scale != 1.0 else ""
	)
	prior_offset = (a.prior_offset_mm, a.prior_yaw_offset_deg)
	prior_tag = (f"-po{a.prior_offset_mm:g}" if a.prior_offset_mm else "") + (
		f"-pyaw{a.prior_yaw_offset_deg:g}" if a.prior_yaw_offset_deg else ""
	)
	if a.drift_alarm and a.localise != "vote":
		ap.error("--drift-alarm requires --localise vote")
	case_args = (a.split, a.cameras)
	ring_tag = ("-ring" if a.ring else "") + ("-vote" if a.localise == "vote" else "")
	vlm_url = a.vlm_url if a.localise == "vote" else None
	seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else list(range(a.seed0, a.seed0 + a.n))
	summary_path = a.out / "summary.json"
	summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
	arms: list[tuple[str, list[dict]]] = []
	if not a.skip_scripted:
		overrides = {"descend_close_ratio": a.descend_close_ratio} if a.descend_close_ratio else {}
		if a.approach_scale != 1.0:
			from digital_twin_armigo.mujoco_cell.physics_expert import ExpertParams

			overrides["hover_move_s"] = ExpertParams.hover_move_s * a.approach_scale
			overrides["descend_s"] = ExpertParams.descend_s * a.approach_scale
		name = (
			"scripted"
			+ (f"-close{a.descend_close_ratio:g}" if a.descend_close_ratio else "")
			+ (f"-as{a.approach_scale:g}" if a.approach_scale != 1.0 else "")
			+ ring_tag
			+ ("-alarm" if a.drift_alarm else "")
			+ ("-pub" if a.executor == "public" else "")
			+ engine_tag
		)
		overrides = overrides or None
		out = a.out / name
		out.mkdir(parents=True, exist_ok=True)
		with ProcessPoolExecutor(workers) as pool:
			rows = list(
				pool.map(
					_scripted,
					[
						(s, case_args, out, overrides, a.ring, a.localise, vlm_url, a.drift_alarm, a.engine, physics,
						 a.executor)
						for s in seeds
					],
				)
			)
		arms.append((name, rows))
	if a.ckpt is not None:
		sys.path.insert(0, str(ROOT / "scripts" / "vla"))
		from eval_closed_loop import managed_policy_server

		name = (
			f"act-{a.ckpt.parent.name}-{a.ckpt.name}"
			+ ("-guard" if a.guard else "")
			+ ring_tag
			+ ("-alarm" if a.drift_alarm else "")
			+ (f"-r{a.replan_interval}" if a.replan_interval else "")
			+ (f"-te{a.temporal_ensemble:g}" if a.temporal_ensemble is not None else "")
			+ (f"-prior-{a.prior_source}" if a.prior_source != "perceived" else "")
			+ (f"-{a.precision}" if a.precision != "bf16" else "")
			+ prior_tag
			+ ("-pub" if a.executor == "public" else "")
			+ engine_tag
		)
		out = a.out / name
		out.mkdir(parents=True, exist_ok=True)
		policy_kw = {"replan_interval": a.replan_interval, "temporal_ensemble": a.temporal_ensemble}
		opts = (
			policy_kw, a.guard, a.ring, a.localise, vlm_url, a.drift_alarm, a.prior_source, a.engine, physics, prior_offset,
			a.executor,
		)  # fmt: skip
		with (
			managed_policy_server(ckpt=a.ckpt, precision=a.precision) as url,
			ProcessPoolExecutor(student_workers) as pool,
		):
			rows = list(pool.map(_student, [(s, case_args, out, url, *opts) for s in seeds]))
		arms.append((out.name, rows))
	for name, rows in arms:
		with (a.out / name / "results.jsonl").open("w", encoding="utf-8") as fh:
			for r in rows:
				fh.write(json.dumps(r, default=str) + "\n")
		summary[name] = summarize(rows)
	summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
	print(json.dumps(summary, indent=2))
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
