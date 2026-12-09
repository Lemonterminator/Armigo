"""M2b corrective grasp demonstrations: the brick moves during the descent and the expert corrects from the moved state.

Per training layout (``--seed0 9720001``, v3 train cases, cameras ``drift``) and per direction (``+`` / ``-``, the
layout's M2a shift plan and its opposite), one episode recorded like ``reverse_grasp_demos`` (ready start, canonical
roll, reverse-planned approach, open-loop grasp tail, latency + backlash), except:

1. When the gripper frame first comes within ``TRIGGER_ABOVE_TOP_M`` (40 mm) of the brick top in the grasp segment,
   the brick is teleported by the plan's 6–8 mm offset (``agent/grasp_perturb.plan_for(seed, "shift")``, sign
   flipped for ``-``), exactly as the M2a ``shift`` condition does.
2. ``LATENCY_FRAMES`` later the expert re-plans on the moved brick (truth; the student sees it in its wrist image):
   new canonical candidate nearest the current roll, and the rest of the old path up to the grasp pose is bent onto
   the new one with a min-jerk blend of the joint offset (zero added velocity at the start, so the commanded motion
   stays continuous). The blend lasts at least ``MIN_BLEND_FRAMES`` (the remaining descent is slowed down if shorter).
3. Then the new candidate's grasp tail (close, clamp wait, lift).

``--no-shift`` records the same layouts and starts without any shift: the matched control data for the BC
comparison (same seeds, same states up to the trigger, same amount of data).

Kept only when the brick is clamped and lifted. ``<out>/results.jsonl`` holds every attempt with its reason
(denominator), the shift record and the correction's start / length / joint jump.

	PYTHONPATH=src python scripts/vla/m2b_shift_demos.py --n 200 --out F:/scratch/speedacc/m2b/demos-shift
	PYTHONPATH=src python scripts/vla/m2b_shift_demos.py --n 200 --out F:/scratch/speedacc/m2b/demos-static --no-shift
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts" / "vla"):
	if str(p) not in sys.path:
		sys.path.insert(0, str(p))

import numpy as np

TRAIN_SEED0 = 9_720_001  # results/act_grasp_speedacc_2026-11-29/manifest.json "train" block
LATENCY_FRAMES = 3  # frames between the shift and the first corrected command (wrist image + inference)
MIN_BLEND_FRAMES = 12  # 0.4 s: the correction blend never runs faster than this


def blend_rest(old: list, i0: int, g_i: int, dq_pre: np.ndarray, dq_g: np.ndarray, pre_i: int) -> list:
	"""Rows ``i0+1 .. g_i`` of ``old`` bent by a min-jerk ramp of the joint offset (``dq_pre`` up to the pre-grasp row,
	then linearly to ``dq_g`` at the grasp row), resampled to at least ``MIN_BLEND_FRAMES`` rows."""
	from digital_twin_armigo.mujoco_cell.physics_expert import _min_jerk

	n_old = g_i - i0
	n = max(n_old, MIN_BLEND_FRAMES)
	s = _min_jerk(n + 1)[1:]
	out = []
	for k in range(1, n + 1):
		x = i0 + k * n_old / n  # fractional index into the old rows
		j = min(math.floor(x), g_i - 1)
		f = x - j
		qa, qb = np.asarray(old[j][0], dtype=np.float64), np.asarray(old[min(j + 1, g_i)][0], dtype=np.float64)
		base = qa + f * (qb - qa)
		w = 0.0 if x <= pre_i else min(1.0, (x - pre_i) / max(g_i - pre_i, 1))
		dq = (1 - w) * dq_pre + w * dq_g
		q = base + s[k - 1] * dq
		row = old[min(round(x), g_i)]
		out.append((q, row[1], row[2]))
	return out


def run_case(seed: int, sign: int, out: Path, video: bool, latency: int, backlash_deg: float, shift: bool) -> dict:
	import reverse_grasp_demos as rgd

	try:
		return _run_case(rgd, seed, sign, out, video, latency, backlash_deg, shift)
	finally:
		while rgd._OPEN:
			rgd._OPEN.pop().cell.close()


def _run_case(rgd, seed, sign, out, video, latency, backlash_deg, shift) -> dict:
	from digital_twin_armigo.agent.act_grasp import canonical_pick
	from digital_twin_armigo.agent.grasp_perturb import TRIGGER_ABOVE_TOP_M, plan_for
	from digital_twin_armigo.agent.perturbations import _set_brick_physics_state
	from digital_twin_armigo.core.constants import FPS
	from digital_twin_armigo.core.physics import NonIdealityCfg, load_physics_spec

	t0 = time.perf_counter()
	tag = "p" if sign > 0 else "m"
	rec: dict = {"seed": seed, "tag": tag, "shift": shift}
	try:
		case = rgd.Case(seed, video)
	except Exception as e:  # noqa: BLE001
		return {**rec, "ok": False, "reason": f"case_build:{type(e).__name__}"}
	p = case.p
	rec["brick_size"] = [float(v) for v in case.layout.brick_size]  # build_grasp_prior_sidecar checks it
	rng = np.random.default_rng([seed, 0xAC7, 0x2B])  # same start for both directions and for the control
	q_home = rgd.sample_ready(rng, case)
	ep = case.episode(q_home)
	ex = case.expert(ep)
	cands = ex.grasp_candidates()
	cand, _ = canonical_pick(cands, float(q_home[4]), p.min_grasp_clearance_m)
	if cand is None:
		return {**rec, "ok": False, "reason": "no_clear_candidate"}
	ok, why = rgd.probe(case, cand)
	if not ok:
		return {**rec, "ok": False, "reason": f"probe_{why}"}
	ep = case.episode(q_home)
	ex = case.expert(ep)
	q_pre = ex._ik(cand["target"] + np.array([0.0, 0.0, p.pregrasp_dz_m]), cand["q"], cand["roll"])
	q_pre[5] = cand["open_g"]
	hover = cand["target"] + np.array([0.0, 0.0, p.hover_z_m - cand["info"]["grasp_z_m"]])
	q_hov = ex._ik(hover, q_pre, cand["roll"])
	q_hov[5] = cand["open_g"]
	back = rgd.min_jerk_path(q_pre, q_hov, p.descend_s, FPS)
	back += rgd.min_jerk_path(q_hov, q_home, rgd.move_secs(q_hov, q_home, 1.2, 1.2), FPS)
	clear = case.path_clearance(ex, back[::3])
	if clear < 0.002:
		return {**rec, "ok": False, "reason": "path_collision"}
	fwd = [(q, 0, "approach") for q in [*back[::-1][1:], q_pre]]
	plan = [(q_home.copy(), 0, "approach")] * 6 + fwd + rgd.grasp_tail(case, ex, cand, q_pre)
	pre_i = 6 + len(fwd) - 1
	g_i = pre_i + round(p.final_descend_s * FPS)  # last row of the final descent (q_g)

	pplan = plan_for(seed, "shift")
	offset = sign * pplan.offset_m
	rec["plan"] = {"shift_mm": pplan.shift_mm, "offset_mm": np.round(offset * 1000, 3).tolist()}
	size = np.asarray(case.layout.brick_size, dtype=np.float64)
	state: dict = {"fired": None, "corrected": None}

	def hook(i, rows, trace):
		if not shift:
			return None
		cell = case.cell
		if state["fired"] is None:
			if rows[i][1] >= 2:
				return None
			pos = np.asarray(cell.brick_pos(), dtype=np.float64)
			above = float(cell.tcp_pos()[2]) - float(pos[2] + size[2] / 2)
			if above > TRIGGER_ABOVE_TOP_M:
				return None
			pos1 = pos.copy()
			pos1[:2] += offset
			_set_brick_physics_state(cell, pos1, np.asarray(cell.brick_quat_xyzw(), dtype=np.float64))
			state["fired"] = i
			state["fire"] = {"row": i, "tcp_above_top_m": round(above, 4), "pos_before": np.round(pos, 5).tolist()}
			trace.event(
				"perturb", "shift", 0, i + 1, stage="fired", **state["fire"], planned_mm=rec["plan"]["offset_mm"]
			)
			return None
		if state["corrected"] is not None or i < state["fired"] + latency:
			return None
		state["corrected"] = i
		if i >= g_i:
			state["late"] = True
			return None
		ex2 = case.expert(ep)
		roll_now = float(cell.joints()[4])
		c2, fell = canonical_pick(ex2.grasp_candidates(), roll_now, p.min_grasp_clearance_m)
		if c2 is None:
			state["no_cand"] = True
			return None
		q_pre2 = ex2._ik(c2["target"] + np.array([0.0, 0.0, p.pregrasp_dz_m]), c2["q"], c2["roll"])
		q_pre2[5] = c2["open_g"]
		q_g2 = c2["q"].copy()
		q_g2[5] = c2["open_g"]
		q_g1 = np.asarray(rows[g_i][0], dtype=np.float64)
		bent = blend_rest(rows, i, g_i, q_pre2 - q_pre, q_g2 - q_g1, pre_i)
		tail = rgd.grasp_tail(case, ex2, c2, q_pre2)[round(p.final_descend_s * FPS) :]  # from q_g2: hold, close, lift
		prev = np.asarray(rows[i][0]) - np.asarray(rows[i - 1][0])
		jump = float(np.max(np.abs((np.asarray(bent[0][0]) - np.asarray(rows[i][0])) - prev)))
		state["corr"] = {
			"row": i,
			"age": i - state["fired"],
			"blend_rows": len(bent),
			"old_rows_left": g_i - i,
			"roll_change_deg": round(math.degrees(c2["roll"] - cand["roll"]), 2),
			"fell_back": fell,
			"dq_pre_max_rad": round(float(np.max(np.abs(q_pre2 - q_pre)[:5])), 4),
			"vel_jump_rad": round(jump, 5),
		}
		trace.event("perturb", "correct", 0, i + 1, stage="corrected", **state["corr"])
		return bent + tail

	spec = load_physics_spec()
	cfg = NonIdealityCfg(
		latency_frames=2,
		backlash_rad=math.radians(backlash_deg),
		velocity_limit_rad_s=spec.arm_actuator.velocity_limit,
		encoder_ticks=4096,
	)
	roll_param = float(cand["roll"]) + math.radians(rng.normal(0.0, rgd.ROLL_PARAM_NOISE_DEG))
	path = out / "episodes" / f"ep_{seed}-{tag}"
	ep = case.episode(q_home, cfg)
	trace, actions = rgd.record_episode(case, ep, plan, path, video, roll_param, hook=hook)
	tel = ep.telemetry()
	z_brick = (
		float(tel["brick_pos"][state["fired"] + 1][2]) if state["fired"] is not None else float(tel["brick_pos"][0][2])
	)
	ok, why = rgd.clamped_and_lifted(ep, z_brick, p)
	if shift and state["fired"] is None:
		ok, why = False, "not_fired"
	elif shift and state.get("corr") is None:
		ok, why = False, "late" if state.get("late") else ("no_candidate" if state.get("no_cand") else "not_corrected")
	rec.update(
		ok=ok,
		reason="ok"
		if ok
		else f"replay_{why}"
		if why in ("no_clamp", "pushed_brick", "jaw_env_collision", "slipped_in_lift")
		else why,
		n_rows=len(actions),
		fire=state.get("fire"),
		corr=state.get("corr"),
		start="ready",
		secs=round(time.perf_counter() - t0, 1),
	)
	rgd.finish_episode(trace, path, ok, {**rec, "seed": seed})
	return rec


def main(argv: list[str] | None = None) -> int:
	from digital_twin_armigo.vla.eval_seeds import DET_EVAL_RANGE, FINAL_TEST_RANGE, G0_SEEDS, RESERVED_RANGES

	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("--out", type=Path, required=True)
	ap.add_argument("--n", type=int, default=200)
	ap.add_argument("--seed0", type=int, default=TRAIN_SEED0)
	ap.add_argument("--signs", default="+,-")
	ap.add_argument("--no-shift", action="store_true", help="matched control: same layouts and starts, no shift")
	ap.add_argument("--workers", type=int, default=6)
	ap.add_argument("--latency", type=int, default=LATENCY_FRAMES, help="frames from the shift to the correction")
	ap.add_argument("--backlash-deg", type=float, default=0.5)
	ap.add_argument("--no-video", action="store_true")
	a = ap.parse_args(argv)
	seeds = list(range(a.seed0, a.seed0 + a.n))
	bad = [s for s in seeds if s in G0_SEEDS or s in DET_EVAL_RANGE or s in FINAL_TEST_RANGE]
	bad += [s for s in seeds for r in RESERVED_RANGES if s in r]
	if bad:
		ap.error(f"training demos must not use evaluation seeds ({bad[:3]}...)")
	signs = [1 if x == "+" else -1 for x in a.signs.split(",")] if not a.no_shift else [1]
	a.out.mkdir(parents=True, exist_ok=True)
	jobs = [(s, g) for s in seeds for g in signs]
	recs = []
	with ProcessPoolExecutor(a.workers) as pool, (a.out / "results.jsonl").open("w", encoding="utf-8") as fh:
		futs = [
			pool.submit(run_case, s, g, a.out, not a.no_video, a.latency, a.backlash_deg, not a.no_shift)
			for s, g in jobs
		]
		for k, f in enumerate(as_completed(futs), 1):
			r = f.result()
			recs.append(r)
			fh.write(json.dumps(r, default=str) + "\n")
			fh.flush()
			if k % 20 == 0 or k == len(futs):
				print(f"[m2b] {k}/{len(futs)} ok {sum(x['ok'] for x in recs)}", flush=True)
	from collections import Counter

	summary = {
		"n": len(recs),
		"ok": sum(r["ok"] for r in recs),
		"reasons": dict(Counter(r["reason"] for r in recs)),
		"age_median": float(np.median([r["corr"]["age"] for r in recs if r.get("corr")] or [np.nan])),
		"blend_rows_median": float(np.median([r["corr"]["blend_rows"] for r in recs if r.get("corr")] or [np.nan])),
	}
	(a.out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
	print(json.dumps(summary), flush=True)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
