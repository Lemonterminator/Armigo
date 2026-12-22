"""M3: the sealed comparison of the frozen candidate against the main script (results/.../final/FREEZE.md).

Arms (same layouts, conditions and perturbation draws):

- ``script``: the scripted open grasp at 0.80x free-space approach (M0 / M2a open arm) for the first grasp.
- ``candidate``: the frozen r1 ACT checkpoint (fp32, live wrist, public executor, perceived prior) for the first grasp
  (static included: deployment does not know whether a bias or shift is present).

Both: G0 contract prefix (drift cameras, vote + drift alarm). After a first grasp that fails on a deployable signal
(an error code), one scripted recovery on the same continuous physics trajectory (scripts/vla/recovery_pairs._recover:
let go, rest pose, re-localise, open 0.80x grasp; the bias is not re-applied: ``fresh``). Conditions ``static`` /
``bias`` / ``shift`` (agent/grasp_perturb.py). Engines: ``mujoco``; ``isaac`` with ``--contact soft``
(ARMIGO_ISAAC_ALIGN contact 3e4 / 300) or ``rigid`` (default PhysX contact; a stress test), CPU PhysX.

	PYTHONPATH=src ARMIGO_CALIB_CACHE=<scratch>/calib_cache python scripts/vla/final_m3.py --seeds final \\
		--confirm-final --engine mujoco --out <scratch>/speedacc/final/mujoco
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts" / "vla"):
	if str(p) not in sys.path:
		sys.path.insert(0, str(p))
from digital_twin_armigo.core.local_paths import local_path

ARMS = ("script", "candidate")
SOFT_CONTACT = '{"contact":{"stiffness":30000,"damping":300}}'
OPEN_SCALE = 0.80


def _overrides() -> dict:
	from digital_twin_armigo.mujoco_cell.physics_expert import ExpertParams

	return {"hover_move_s": ExpertParams.hover_move_s * OPEN_SCALE, "descend_s": ExpertParams.descend_s * OPEN_SCALE}


BRIDGE_START_TIMEOUT_S = 420.0


def _ensure_bridge(log_dir: Path) -> None:
	"""Start this worker's Isaac server under a watchdog (infrastructure only, no effect on a trial): a server that
	reports ready but never answers the handshake (seen 3 of 6 workers on the first sealed attempt) is killed and a
	new one started, up to three tries."""
	import threading

	import psutil

	from digital_twin_armigo.isaac_bridge import mirror

	if "default" in mirror._BRIDGES:
		return
	for attempt in range(3):
		holder: dict = {}

		def make(attempt=attempt, holder=holder):
			try:
				holder["bridge"] = mirror.IsaacBridge(headless=True, log_dir=log_dir / f"try{attempt}")
			except Exception as e:  # noqa: BLE001
				holder["error"] = e

		t = threading.Thread(target=make, daemon=True)
		t.start()
		t.join(BRIDGE_START_TIMEOUT_S)
		if "bridge" in holder:
			mirror._BRIDGES["default"] = holder["bridge"]
			return
		for child in psutil.Process().children(recursive=True):  # the hung server (and its kit children)
			try:
				child.kill()
			except psutil.Error:
				pass
		t.join(60)
	raise RuntimeError("Isaac bridge did not start in three tries")


def _trial(args: tuple, *, observer=None) -> dict:
	seed, cond, arm, out, url, engine, followup, capture_policy = args
	if engine == "mujoco":
		os.environ["CUDA_VISIBLE_DEVICES"] = ""  # policy on the server; rendering is GL
	import numpy as np
	from eval_act_grasp import _cell_factory, make_case
	from recovery_pairs import _recover, _summary

	from digital_twin_armigo.agent.act_grasp import _build_twin, _run_prefix, _verify_hold
	from digital_twin_armigo.agent.grasp_perturb import DescentShift, plan_for
	from digital_twin_armigo.agent.handoff import DEFAULT_HANDOFF, GraspClock

	plan = plan_for(seed, cond)
	case = make_case(seed)
	cdir = out / cond / arm / f"case-{seed}"
	row: dict = {"seed": seed, "condition": cond, "arm": arm, "engine": engine, "plan": plan.as_dict()}
	policy = capture = None
	twin = trace = None
	try:
		if engine == "isaac":
			_ensure_bridge(out / "bridge-logs" / f"pid{os.getpid()}")
		if arm == "candidate":
			from digital_twin_armigo.vla.client_policy import ChunkClientPolicy, RemoteChunkPredictor

			if capture_policy:
				from ppo_followup_probe import CapturingPredictor

				capture = CapturingPredictor(url)
			predictor = capture if capture is not None else RemoteChunkPredictor(url, timeout_s=60.0)
			policy = ChunkClientPolicy(predictor, replan_interval=50)
		twin, trace = _build_twin(
			case,
			cdir,
			policy=policy,
			hybrid=True,
			localise="vote",
			drift_alarm=True,
			executor="public",
			prior_source="perceived",
			expert_overrides=_overrides() if arm == "script" else None,
			cell_factory=_cell_factory(engine, cdir),
		)
		twin.student_grasp = arm == "candidate"
		if observer is not None:
			observer.attach(twin, policy)
		z0, error = _run_prefix(twin)
		row["prefix_error"] = error
		if error:
			return row
		shift = DescentShift(plan) if cond == "shift" else None
		clock = GraspClock(DEFAULT_HANDOFF)
		clock.reset(z0=z0)
		twin.clock = clock
		twin.perturb = shift
		attempt_start = twin.ep.n_frames
		if followup:
			move_origin = np.array(twin.cell.brick_pos()[:2], dtype=np.float64)
			if shift is not None:

				def track_shift(twin, obs, phase):
					event = shift(twin, obs, phase)
					if event and event["stage"] == "fired":
						# Snapshot the actual relocation before the next gripper command.
						move_origin[:] = twin.cell.brick_pos()[:2]
					return event

				twin.perturb = track_shift
		if capture is not None or observer is not None:
			from digital_twin_armigo.agent.grasp_probe import CenteringProbe

			centering = CenteringProbe()
			twin.on_frame = centering
		if cond == "bias":
			twin.perceive_bias = plan
		error = twin._grasp()
		if not error and twin.held is not None and not twin.expert.lost:
			_verify_hold(twin, clock)
		first = _summary(twin, clock, error, int(clock.grasp_start or 0), student=arm == "candidate")
		h = clock.summary(twin.segments, student=arm == "candidate")
		first["handoff_frames"] = h.get("handoff")  # frames from the grasp start to the stable hand-off
		first["first_close_cmd"] = h.get("first_close_cmd")
		first["grasp_seg_reason"] = h.get("grasp_seg_reason")
		first["policy_faults"] = int(getattr(twin, "policy_faults", 0))
		first["fallback"] = any(e.get("kind") == "policy_fault_regrasp" for e in twin.record.events)
		if followup:
			first.update(
				attempt_start_frame=attempt_start,
				moved_mm=float(np.linalg.norm(twin.cell.brick_pos()[:2] - move_origin) * 1000),
				moved_reference="after_shift"
				if shift is not None and shift.fired_frame is not None
				else "before_attempt",
				first_contact=h.get("first_contact"),
				lift_start=h.get("lift_start"),
				lift_end=h.get("lift_end"),
				lift_seg_reason=h.get("lift_seg_reason"),
			)
		if capture is not None or observer is not None:
			first["centering"] = centering.summary()
			twin.on_frame = None
		if observer is not None:
			row.update(observer.finish(twin, clock, first, cdir))
		if capture is not None:
			capture.write(cdir / "policy_inputs.json.gz")
			tel = twin.ep.telemetry()
			start = first["grasp_start"] if first["grasp_start"] is not None else attempt_start
			stop = first["end_frame"]
			fields = ("q_cmd", "qpos", "tcp_pos", "brick_pos", "pinch_normal")
			np.savez_compressed(
				cdir / "first_telemetry.npz",
				frame=np.arange(start, stop),
				**{field: tel[field][start:stop] for field in fields},
			)
		row["first"] = first
		row["shift"] = None if shift is None else shift.record
		twin.perturb = None
		twin.clock = None
		if first["stable"]:
			row["recovery"] = None
		elif not error:
			row["recovery"] = "undetected"
		else:
			row["recovery"] = _recover(twin, "script", "fresh", None, plan if cond == "bias" else None, _overrides())
		row["overall"] = bool(first["stable"] or (isinstance(row["recovery"], dict) and row["recovery"]["stable"]))
		row["episode_frames"] = int(twin.ep.n_frames)
		row["brick_final"] = np.round(np.asarray(twin.cell.brick_pos(), dtype=np.float64), 5).tolist()
	except Exception as e:  # noqa: BLE001 - a crashed trial is a reported failure (infrastructure: rerun, linked)
		row["crash"] = f"{type(e).__name__}: {e}"[:400]
	finally:
		if policy is not None:
			policy.close()
		if trace is not None:
			try:
				trace.finish(row, {"engine": engine, "case": list(case), "arm": arm})
			except Exception as e:  # noqa: BLE001
				row["trace_error"] = str(e)[:200]
		if observer is not None:
			observer.close(twin)
	return row


def main(argv: list[str] | None = None) -> int:
	from eval_closed_loop import managed_policy_server

	from digital_twin_armigo.vla.eval_seeds import (
		FINAL_TEST_SEEDS,
		PPO_FOLLOWUP_SEALED_SEEDS,
		RL_PPO_DEV_RANGE,
		SPEEDACC_RECOVERY_RANGE,
	)

	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("--out", type=Path, required=True)
	ap.add_argument(
		"--seeds", required=True, help="'final', 'ppo-followup-final', 'rl-dev:COUNT' or comma-separated dev seeds"
	)
	ap.add_argument("--confirm-final", action="store_true")
	ap.add_argument("--confirm-ppo-followup-final", action="store_true")
	ap.add_argument(
		"--followup-diagnostics", action="store_true", help="measure first-attempt movement and additional stage events"
	)
	ap.add_argument(
		"--capture-policy", action="store_true", help="archive exact FP32 policy requests and first-attempt telemetry"
	)
	ap.add_argument("--engine", choices=("mujoco", "isaac"), default="mujoco")
	ap.add_argument("--contact", choices=("soft", "rigid"), default="soft", help="Isaac contact model")
	ap.add_argument("--arms", default=",".join(ARMS))
	ap.add_argument("--conditions", default="static,bias,shift")
	ap.add_argument("--ckpt", type=Path, default=local_path("scratch", "grpo/r1/iter-0060"))
	ap.add_argument("--workers", type=int, default=None)
	a = ap.parse_args(argv)
	if a.seeds == "final":
		if not a.confirm_final:
			ap.error("--seeds final is the sealed test: pass --confirm-final")
		seeds = list(FINAL_TEST_SEEDS)
	elif a.seeds == "ppo-followup-final":
		if not a.confirm_ppo_followup_final or not a.followup_diagnostics or a.capture_policy:
			ap.error(
				"ppo-followup-final requires --confirm-ppo-followup-final and --followup-diagnostics, without policy capture"
			)
		seeds = list(PPO_FOLLOWUP_SEALED_SEEDS)
	else:
		if a.seeds.startswith("rl-dev:"):  # RL round 2026-11-30 development block, e.g. rl-dev:400
			n = int(a.seeds.split(":", 1)[1])
			seeds = list(RL_PPO_DEV_RANGE[:n])
		else:
			seeds = [int(x) for x in a.seeds.split(",")]
		if any(s not in SPEEDACC_RECOVERY_RANGE and s not in RL_PPO_DEV_RANGE for s in seeds):
			ap.error(f"dev validation seeds come from {SPEEDACC_RECOVERY_RANGE} or {RL_PPO_DEV_RANGE}")
	if a.engine == "isaac":
		os.environ["ARMIGO_ISAAC_PHYSICS_DEVICE"] = "cpu"
		if a.contact == "soft":
			os.environ["ARMIGO_ISAAC_ALIGN"] = SOFT_CONTACT
		else:
			os.environ.pop("ARMIGO_ISAAC_ALIGN", None)
	workers = a.workers or (14 if a.engine == "mujoco" else 6)
	arms, conds = a.arms.split(","), a.conditions.split(",")
	if a.capture_policy and not (a.followup_diagnostics and arms == ["candidate"] and a.engine == "mujoco"):
		ap.error("--capture-policy requires --followup-diagnostics, --arms candidate and --engine mujoco")
	if a.followup_diagnostics and a.out.exists() and any(a.out.iterdir()):
		ap.error("follow-up evaluation requires a fresh output directory")
	a.out.mkdir(parents=True, exist_ok=True)
	(a.out / "protocol.json").write_text(
		json.dumps(
			{
				"seeds": [seeds[0], seeds[-1], len(seeds)],
				"engine": a.engine,
				"contact": a.contact if a.engine == "isaac" else None,
				"isaac_align": os.environ.get("ARMIGO_ISAAC_ALIGN"),
				"arms": arms,
				"conditions": conds,
				"ckpt": str(a.ckpt),
				**(
					{"followup_diagnostics": True, "capture_policy": a.capture_policy} if a.followup_diagnostics else {}
				),
				"open_scale": OPEN_SCALE,
				"retry": "scripted, fresh perception, one attempt",
			},
			indent=1,
		),
		encoding="utf-8",
	)
	need_server = "candidate" in arms
	ctx = managed_policy_server(ckpt=a.ckpt, precision="fp32") if need_server else None
	url = ctx.__enter__() if ctx is not None else None
	try:
		for cond in conds:
			for arm in arms:
				res = a.out / cond / arm / "results.jsonl"
				if res.exists():
					print(f"[m3] skip {cond}/{arm} (done)", flush=True)
					continue
				res.parent.mkdir(parents=True, exist_ok=True)
				part = res.with_name("partial.jsonl")
				rows = []
				trial_flags = (cond, arm, a.out, url, a.engine, a.followup_diagnostics, a.capture_policy)

				with ProcessPoolExecutor(workers) as pool, part.open("w", encoding="utf-8") as fh:
					for r in pool.map(_trial, ((seed, *trial_flags) for seed in seeds)):
						rows.append(r)
						fh.write(json.dumps(r, default=str) + "\n")
						fh.flush()
						if len(rows) % 50 == 0:
							print(f"[m3] {a.engine} {cond}/{arm} {len(rows)}/{len(seeds)}", flush=True)
				bad = [i for i, r in enumerate(rows) if r.get("crash")]
				if bad:  # infrastructure failures: one linked rerun, the original crash kept in the row
					with ProcessPoolExecutor(min(workers, len(bad))) as pool:
						again = list(pool.map(_trial, ((rows[i]["seed"], *trial_flags) for i in bad)))
					for i, r in zip(bad, again, strict=True):
						r["rerun_of_crash"] = rows[i]["crash"]
						rows[i] = r
					with part.open("w", encoding="utf-8") as fh:
						for r in rows:
							fh.write(json.dumps(r, default=str) + "\n")
				part.replace(res)
				first = sum(bool((r.get("first") or {}).get("stable")) for r in rows)
				overall = sum(bool(r.get("overall")) for r in rows)
				crash = sum(bool(r.get("crash")) for r in rows)
				print(
					f"[m3] {a.engine} {cond}/{arm}: first {first}, overall {overall}, crash {crash} /{len(rows)}",
					flush=True,
				)
	finally:
		if ctx is not None:
			ctx.__exit__(None, None, None)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
