"""Dump what the top-view brick perception saw for v3 ``drift`` cases, for offline diagnosis of mislocalisation.

Rebuilds each case as ``wrist_orbit_localise.py`` does (``ExpertTracer``, realistic sensing, ``prepare`` then
``_perceive``) and saves, per seed, ``<out>/dump/<seed>.npz``: the exact noisy top depth ``locate_brick`` received,
the empty-bowl baseline depth, the top RGB, a MuJoCo segmentation render of the top camera (body id per pixel),
the estimated and true camera poses, the bowl positions the agent used, the true brick pose and size, the perceived
estimate, and the body names. Nothing in the agent changes.

	PYTHONPATH=src CUDA_VISIBLE_DEVICES= python scripts/vla/topview_misloc_dump.py --out C:/scratch/reverse-act/topview-misloc
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
	sys.path.insert(0, str(ROOT / "src"))


def make_case(seed: int) -> list:
	return [seed, bool(seed % 2), seed % 6, {"scene": "v3", "split": "train", "cameras": "drift", "oracle": "bowls"}]


def _segmentation(cell, camera: str) -> np.ndarray:
	"""Body id of every pixel of ``camera`` (-1 off any geom)."""
	from digital_twin_armigo.mujoco_cell._mj import mujoco

	r = cell.renderer
	r.disable_depth_rendering()
	r.enable_segmentation_rendering()
	try:
		r.update_scene(cell.data, camera)
		seg = r.render().copy()
	finally:
		r.disable_segmentation_rendering()
	geom = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
	body = np.where(geom >= 0, cell.model.geom_bodyid[np.clip(geom, 0, None)], -1)
	return body.astype(np.int32)


def run_case(args: tuple) -> dict:
	os.environ["CUDA_VISIBLE_DEVICES"] = ""
	seed, out = args
	from digital_twin_armigo.agent.student_rollout import ExpertTracer
	from digital_twin_armigo.agent.twin_mujoco import sample_case, true_world_from_cam
	from digital_twin_armigo.agent.twin_record import EpisodeTrace
	from digital_twin_armigo.mujoco_cell._mj import mujoco

	tmp = Path(tempfile.mkdtemp(prefix=f"tvm-{seed}-"))
	twin = ExpertTracer(sample_case(*make_case(seed)), None, EpisodeTrace(tmp, video=False), sensing="realistic")
	try:
		if err := twin.prepare():
			return {"seed": seed, "error": err}
		captured = {}
		orig = twin._top_depth

		def spy():
			d = orig()
			captured["depth"] = d.copy()
			return d

		twin._top_depth = spy
		err = twin._perceive()
		twin._top_depth = orig
		cell, lay = twin.cell, twin.layout
		# The bowls as the agent would perceive them without the oracle: in the estimated camera frame, from the
		# empty-bowl reference depth and the top colour image, exactly as TwinMujoco._sense_bowls calls it.
		from digital_twin_armigo.agent.perception import bands_for, locate_bowls

		rgb_by_slot = {
			**lay.bowl_rgb,
			**{f"extra:{i}": rgb for i, (_, _, _, rgb) in enumerate(lay.extra_bowls)},
		}
		seen = locate_bowls(
			cell.rgb("top"),
			twin._baseline_depth,
			twin._cam_k,
			twin._cam_est,
			engine=twin.engine,
			bands=bands_for(rgb_by_slot, engine=twin.engine),
		)
		seen_xy = np.array([seen[n].xy[:2] if seen.get(n) is not None else (np.nan, np.nan) for n in twin.bowls])
		rot = cell.data.xmat[cell.brick_body].reshape(3, 3)
		est = twin.brick_est
		m = cell.model
		names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or f"body{i}" for i in range(m.nbody)]
		np.savez_compressed(
			out / "dump" / f"{seed}.npz",
			depth=captured["depth"].astype(np.float32),
			baseline=np.asarray(twin._baseline_depth, dtype=np.float32),
			rgb=cell.rgb("top").copy(),
			seg_body=_segmentation(cell, "top"),
			cam_k=np.asarray(twin._cam_k),
			cam_est=np.asarray(twin._cam_est),
			cam_true=np.asarray(true_world_from_cam(lay.top)),
			bowls=np.array([np.asarray(v, dtype=np.float64)[:2] for v in twin.bowls.values()]),
			bowl_names=np.array(list(twin.bowls)),
			bowls_seen=seen_xy.astype(np.float64),
			brick_pos=cell.brick_pos().copy(),
			brick_yaw=math.atan2(rot[1, 0], rot[0, 0]),
			brick_size=np.asarray(lay.brick_size, dtype=np.float64),
			est_pos=np.asarray(est.pos) if est is not None else np.full(3, np.nan),
			est_size=np.asarray(est.size) if est is not None else np.full(3, np.nan),
			est_footprint=np.asarray(est.footprint_m) if est is not None else np.full(2, np.nan),
			distractors=np.asarray(lay.distractors, dtype=np.float64).reshape(-1, 6),
			clutter=np.asarray(lay.clutter, dtype=np.float64).reshape(-1, 6),
			body_names=np.array(names),
			brick_body=int(cell.brick_body),
			joints=cell.joints().copy(),
		)
		row = {"seed": seed, "perceive_error": err}
		if est is not None:
			row["top_err_mm"] = float(np.linalg.norm(est.pos[:2] - cell.brick_pos()[:2]) * 1000)
			row["size_correct"] = bool(np.allclose(est.size, lay.brick_size))
		return row
	except Exception as e:  # noqa: BLE001 - a crashed case is reported, not fatal
		return {"seed": seed, "error": f"crash:{type(e).__name__}:{e}"}
	finally:
		twin.cell.close()


def main(argv: list[str] | None = None) -> int:
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("--out", type=Path, required=True)
	ap.add_argument("--seed0", type=int, default=3001201)
	ap.add_argument("--n", type=int, default=60)
	ap.add_argument("--workers", type=int, default=6)
	a = ap.parse_args(argv)
	(a.out / "dump").mkdir(parents=True, exist_ok=True)
	seeds = range(a.seed0, a.seed0 + a.n)
	with ProcessPoolExecutor(a.workers) as pool:
		rows = list(pool.map(run_case, [(s, a.out) for s in seeds]))
	with (a.out / "dump_index.jsonl").open("w", encoding="utf-8") as fh:
		for r in rows:
			fh.write(json.dumps(r) + "\n")
	print(json.dumps(rows))
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
