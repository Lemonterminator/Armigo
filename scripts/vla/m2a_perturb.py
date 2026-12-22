"""M2a: can the frozen r1 react to a perturbation? Five arms x three conditions on the same fresh layouts.

Arms (``--arms``): ``open`` (the scripted open-loop grasp, ``--open-scale`` its free-space approach scale from M0),
``w2s`` / ``w2a`` (scripted wrist-checked descent, agent/grasp_loop.py: hover + 35 mm, sync / async 0.10 s), ``live``
(r1 with live wrist images), ``frozen`` (r1 with the wrist image frozen: at the grasp start for static / bias, the
last image before the shift for shift; everything else identical). Conditions (``--conditions``): ``static``, ``bias``
(shared perception bias, 6-8 mm + signed 4 deg), ``shift`` (6-8 mm brick displacement 40 mm above its top during the
descent, yaw 0); agent/grasp_perturb.py draws them from the seed, the same for every arm.

Every trial uses the G0 contract (drift cameras, vote + drift alarm, perceived prior, fp32) and ``--executor``
(default public). Per trial the result row adds: the perturbation plan and its measured displacement, every ACT chunk
query (episode frame, segment frame), the wrist checks of the scripted arms, the brick's projection in the wrist
camera at each query (visibility), and the TCP / brick tracks of the grasp (``track``: frame, tcp xyz, brick xyz).

	PYTHONPATH=src python scripts/vla/m2a_perturb.py --seed0 9700001 --n 60 --out <scratch>/speedacc/m2a \\
		--ckpt <scratch>/grpo/r1/iter-0060 [--near-replan 10]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts" / "vla"):
	if str(p) not in sys.path:
		sys.path.insert(0, str(p))
from digital_twin_armigo.core.local_paths import local_path

ARMS = ("open", "w2s", "w2a", "live", "frozen", "frozen_approach")
ACT_ARMS = ("live", "frozen", "frozen_approach")  # frozen_approach: blind approach only (see HybridTwin.freeze_wrist)
NEAR_HEIGHT_M = 0.05  # gripper frame below this over the perceived brick top: --near-replan applies


def wrist_projection(cell) -> dict:
	"""Brick centre in the wrist camera (truth; visibility diagnostic only): normalised image coords and in-view."""
	from digital_twin_armigo.mujoco_cell._mj import mujoco

	m, d = cell.model, cell.data
	cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")
	pos, rot = d.cam_xpos[cid], d.cam_xmat[cid].reshape(3, 3)
	pc = rot.T @ (np.asarray(cell.brick_pos(), dtype=np.float64) - pos)  # camera frame: -z forward (MuJoCo)
	if pc[2] >= 0:
		return {"in_view": False, "behind": True}
	fy = 1.0 / np.tan(np.radians(float(m.cam_fovy[cid])) / 2)
	u, v = fy * pc[0] / -pc[2] * 480 / 640, fy * pc[1] / -pc[2]  # 640x480 image, normalised to [-1, 1]
	return {"in_view": bool(abs(u) < 1 and abs(v) < 1), "u": round(float(u), 3), "v": round(float(v), 3)}


class LoggedPolicy:
	"""ChunkClientPolicy wrapper: logs every new chunk (a predictor call) with the episode frame, and optionally
	replans every ``near_replan`` frames once the gripper frame is within NEAR_HEIGHT_M of the perceived brick top
	(the deployable estimate, never truth)."""

	def __init__(self, inner, near_replan: int | None = None) -> None:
		self.inner = inner
		self.near_replan = near_replan
		self.base_replan = inner.replan_interval
		self.twin = None
		self.log: list[dict] = []

	def __getattr__(self, k):
		return getattr(self.inner, k)

	def start(self, task, segment_id):
		self.inner.start(task, segment_id)

	def set_grasp_prior(self, prior):
		self.inner.set_grasp_prior(prior)

	def close(self):
		self.inner.close()

	def act(self, obs):
		twin = self.twin
		near = False
		if self.near_replan is not None and twin is not None and twin.brick_est is not None:
			top = float(twin.brick_est.pos[2] + twin.brick_est.size[2] / 2)
			near = float(twin.cell.tcp_pos()[2]) - top < NEAR_HEIGHT_M
			self.inner.replan_interval = self.near_replan if near else self.base_replan
		calls = self.inner.stats.calls
		step = self.inner.act(obs)
		if self.inner.stats.calls != calls:
			row = {"frame": int(obs.frame), "segment_frame": int(obs.segment_frame), "kind": obs.task.get("kind")}
			if twin is not None:
				row["near"] = near
				row["wrist"] = wrist_projection(twin.cell)
			self.log.append(row)
		return step


class Tracker:
	"""Per-frame TCP / brick truth track of the grasp (perturb hook chained after the condition's own)."""

	def __init__(self, inner=None) -> None:
		self.inner, self.rows = inner, []

	def __call__(self, twin, obs, phase):
		out = self.inner(twin, obs, phase) if self.inner is not None else None
		seg = getattr(twin, "_open_segment", None)
		self.rows.append(
			[int(twin.ep.n_frames), None if seg is None else seg["kind"]]
			+ np.round(np.asarray(twin.cell.tcp_pos(), dtype=np.float64), 5).tolist()
			+ np.round(np.asarray(twin.cell.brick_pos(), dtype=np.float64), 5).tolist()
		)
		return out


def _trial(args: tuple) -> dict:
	seed, arm, cond, out, url, cfg = args
	if arm in ("open", "w2s", "w2a"):
		os.environ["CUDA_VISIBLE_DEVICES"] = ""
	from eval_act_grasp import make_case

	from digital_twin_armigo.agent.act_grasp import grasp_trial
	from digital_twin_armigo.agent.grasp_perturb import DescentShift, plan_for
	from digital_twin_armigo.mujoco_cell.physics_expert import ExpertParams

	plan = plan_for(seed, cond)
	shift = DescentShift(plan) if cond == "shift" else None
	tracker = Tracker(shift)
	case = make_case(seed)
	policy = predictor = None
	kw: dict = {"localise": "vote", "drift_alarm": True, "executor": cfg["executor"], "perturb": tracker}
	if arm in ("open", "w2s", "w2a"):
		kw["motion"] = "open" if arm == "open" else arm
		kw["segmenter"] = cfg["wrist_segmenter"]  # the wrist checks' segmenter (w2s / w2a; open never looks)
		if arm == "open" and cfg["open_scale"] != 1.0:
			s = cfg["open_scale"]
			kw["expert_overrides"] = {
				"hover_move_s": ExpertParams.hover_move_s * s,
				"descend_s": ExpertParams.descend_s * s,
			}
	else:
		from digital_twin_armigo.vla.client_policy import ChunkClientPolicy, RemoteChunkPredictor

		predictor = RemoteChunkPredictor(url, timeout_s=30.0)
		policy = LoggedPolicy(ChunkClientPolicy(predictor, replan_interval=50), cfg["near_replan"])
		kw["policy"] = policy
		kw["prior_source"] = "perceived"

	def setup(twin):
		if cond == "bias":
			twin.perceive_bias = plan
		if policy is not None:
			policy.twin = twin
			if arm in ("frozen", "frozen_approach"):
				twin.freeze_wrist = ("perturb" if cond == "shift" else "grasp") + (
					"_approach" if arm != "frozen" else ""
				)

	kw["setup"] = setup
	try:
		r = grasp_trial(case, out / f"case-{seed}", **kw)
	except Exception as e:  # noqa: BLE001 - a crashed trial is a reported failure
		r = {"case": case, "lifted": False, "error": f"crash:{type(e).__name__}:{e}"}
	finally:
		if policy is not None:
			policy.close()
	r["arm"], r["condition"], r["plan"] = arm, cond, plan.as_dict()
	r["shift"] = None if shift is None else shift.record
	r["chunks"] = None if policy is None else policy.log
	ev_path = out / f"case-{seed}" / "events.jsonl"
	if ev_path.exists():
		ev = [json.loads(x) for x in ev_path.read_text(encoding="utf-8").splitlines() if x.strip()]
		r["wrist_fixes"] = [
			{k: e.get(k) for k in ("frame", "height_m", "found", "accepted", "mode", "latency_s", "error_xy_mm")}
			for e in ev
			if e.get("kind") == "wrist_fix"
		]
		r["bias_event"] = next((e for e in ev if e.get("kind") == "perceive_bias"), None)
	r["track"] = [row for row in tracker.rows if row[1] in ("grasp", "lift")]
	return r


def main(argv: list[str] | None = None) -> int:
	from eval_closed_loop import managed_policy_server

	from digital_twin_armigo.agent.grasp_perturb import CONDITIONS

	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("--out", type=Path, required=True)
	ap.add_argument("--seed0", type=int, default=9700001)
	ap.add_argument("--n", type=int, default=60)
	ap.add_argument("--seeds", default=None, help="comma-separated explicit seeds (overrides --seed0/--n)")
	ap.add_argument("--arms", default=",".join(ARMS))
	ap.add_argument("--conditions", default=",".join(CONDITIONS))
	ap.add_argument("--ckpt", type=Path, default=local_path("scratch", "grpo/r1/iter-0060"))
	ap.add_argument("--executor", choices=("legacy", "public"), default="public")
	ap.add_argument("--open-scale", type=float, default=1.0, help="open arm: free-space approach scale (from M0)")
	ap.add_argument("--near-replan", type=int, default=None, help="ACT arms: replan interval near the table")
	ap.add_argument(
		"--wrist-segmenter",
		choices=("lab", "silhouette", "unet"),
		default="silhouette",
		help="w2s / w2a wrist-check segmenter: silhouette (the localisation ring's; lab fails on v3 bricks: BAD_FOOTPRINT)",
	)
	ap.add_argument("--workers", type=int, default=8)
	ap.add_argument("--student-workers", type=int, default=8)
	a = ap.parse_args(argv)
	from digital_twin_armigo.vla.eval_seeds import DET_EVAL_RANGE, FINAL_TEST_RANGE, G0_SEEDS

	seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else list(range(a.seed0, a.seed0 + a.n))
	if any(s in r for s in seeds for r in (G0_SEEDS, DET_EVAL_RANGE, FINAL_TEST_RANGE)):
		ap.error("M2a uses fresh layouts (results/act_grasp_speedacc_2026-11-29/manifest.json), not G0/det/final")
	arms, conds = a.arms.split(","), a.conditions.split(",")
	cfg = {
		"executor": a.executor,
		"open_scale": a.open_scale,
		"near_replan": a.near_replan,
		"wrist_segmenter": a.wrist_segmenter,
	}
	a.out.mkdir(parents=True, exist_ok=True)
	(a.out / "protocol.json").write_text(
		json.dumps({"seeds": seeds, "arms": arms, "conditions": conds, "ckpt": str(a.ckpt), **cfg}, indent=1),
		encoding="utf-8",
	)
	tag = f"-nr{a.near_replan}" if a.near_replan else ""
	script_arms = [x for x in arms if x in ("open", "w2s", "w2a")]
	act_arms = [x for x in arms if x in ACT_ARMS]

	def run(arm, url, workers):
		for cond in conds:
			out = a.out / cond / (arm + (tag if arm in ACT_ARMS else ""))
			if (out / "results.jsonl").exists():
				print(f"[m2a] skip {cond}/{out.name} (done)", flush=True)
				continue
			out.mkdir(parents=True, exist_ok=True)
			with ProcessPoolExecutor(workers) as pool:
				rows = list(pool.map(_trial, [(s, arm, cond, out, url, cfg) for s in seeds]))
			with (out / "results.jsonl").open("w", encoding="utf-8") as fh:
				for r in rows:
					fh.write(json.dumps(r, default=str) + "\n")
			ok = sum(bool((r.get("handoff") or {}).get("stable_handoff")) for r in rows)
			print(
				f"[m2a] {cond}/{out.name}: stable hand-off {ok}/{len(rows)}, lifted {sum(r['lifted'] for r in rows)}",
				flush=True,
			)

	for arm in script_arms:
		run(arm, None, a.workers)
	if act_arms:
		with managed_policy_server(ckpt=a.ckpt, precision="fp32") as url:
			for arm in act_arms:
				run(arm, url, a.student_workers)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
