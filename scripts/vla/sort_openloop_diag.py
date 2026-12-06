#!/usr/bin/env python
"""Step 5 (and post-BC eval): Open-loop first-chunk separation diagnostic on dev128.

Given the exact same frame-0 held-brick observation and identical initial flow noise (noise_seed),
queries the policy twice (green vs pink instruction) and measures whether the predicted chunk
endpoints move toward their respective target plates (at k=50 chunk end and k=10 replan horizon).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
	sys.path.insert(0, str(ROOT / "src"))

from digital_twin_armigo.inspection_scorer import default_sup_scorer
from digital_twin_armigo.mujoco_cell.grasp_geometry import Kinematics
from digital_twin_armigo.vla.client_policy import extract_student_images
from digital_twin_armigo.vla.sort_carry import (
	DEFAULT_DETECTOR,
	DEFAULT_SCRATCH_ROOT,
	close_twin,
	make_sort_remote_predictor,
	make_sort_task,
	managed_sort_policy_server,
	restore_held_start,
	wilson_ci,
)


def _unit_vec(a: np.ndarray, b: np.ndarray) -> np.ndarray:
	d = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
	n = float(np.linalg.norm(d))
	return d / max(n, 1e-9)


def _eval_horizon_step(
	kin: Kinematics,
	p0: np.ndarray,
	u_green: np.ndarray,
	u_pink: np.ndarray,
	chunk_g: np.ndarray,
	chunk_p: np.ndarray,
	idx: int,
) -> dict[str, Any]:
	pg = kin.site_pose(chunk_g[idx])[0][:2]
	pp = kin.site_pose(chunk_p[idx])[0][:2]
	dg = pg - p0
	dp = pp - p0
	dg_on_ug = float(np.dot(dg, u_green))
	dg_on_up = float(np.dot(dg, u_pink))
	dp_on_up = float(np.dot(dp, u_pink))
	dp_on_ug = float(np.dot(dp, u_green))
	sep_mm = float(np.linalg.norm(pg - pp) * 1000.0)
	g_ok = dg_on_ug > max(0.0, dg_on_up)
	p_ok = dp_on_up > max(0.0, dp_on_ug)
	separated = bool(g_ok and p_ok and sep_mm >= 5.0)
	cos_g = dg_on_ug / max(float(np.linalg.norm(dg)), 1e-9)
	cos_p = dp_on_up / max(float(np.linalg.norm(dp)), 1e-9)
	return {
		"sep_mm": round(sep_mm, 2),
		"g_dir_ok": g_ok,
		"p_dir_ok": p_ok,
		"separated": separated,
		"dg_proj_green_mm": round(dg_on_ug * 1000.0, 2),
		"dp_proj_pink_mm": round(dp_on_up * 1000.0, 2),
		"cos_g": round(cos_g, 4),
		"cos_p": round(cos_p, 4),
	}


def run_openloop_diag(
	*,
	starts_root: Path,
	detector: Path,
	out_path: Path,
	name: str,
	ckpt: Path | None = None,
	init_from: str | None = None,
	normalizer: Path | None = None,
	init_seed: int = 20261202,
	ood: bool = False,
	log_dir: Path | None = None,
) -> dict[str, Any]:
	sum_file = starts_root / "starts_summary.json"
	if sum_file.is_file():
		starts_summary = json.loads(sum_file.read_text(encoding="utf-8"))
		start_dirs = [Path(d) for d in starts_summary["accepted_dirs"]]
	else:
		start_dirs = sorted(p for p in starts_root.iterdir() if p.is_dir() and (p / "start_meta.json").is_file())
		if not start_dirs:
			raise FileNotFoundError(f"no start_meta.json dirs found in {starts_root}")

	t0 = time.perf_counter()
	scorer = default_sup_scorer(detector)
	rows: list[dict[str, Any]] = []
	aa_control_diffs: list[float] = []

	try:
		with (
			managed_sort_policy_server(
				ckpt=ckpt,
				init_from=init_from,
				normalizer=normalizer,
				init_seed=init_seed,
				log_dir=log_dir,
			) as url,
			make_sort_remote_predictor(url) as pred,
			tempfile.TemporaryDirectory(prefix="armigo-openloop-", ignore_cleanup_errors=True) as tmp,
		):
			tmp_path = Path(tmp)
			for idx, sdir in enumerate(start_dirs):
				twin, meta = restore_held_start(sdir, scorer, tmp_path / f"ol_{idx}", video=False)
				try:
					obs0 = twin._observe()
					imgs0 = extract_student_images(twin.record._render(twin.cell))
					kin = Kinematics(twin.cell)
					p0 = kin.site_pose(obs0["q"])[0][:2]
					true_g = np.asarray(twin._true_bowl_xy("green"), dtype=np.float64)
					true_p = np.asarray(twin._true_bowl_xy("pink"), dtype=np.float64)
					u_g = _unit_vec(p0, true_g)
					u_p = _unit_vec(p0, true_p)
					seed = int(meta["case"][0])
					noise_seed = seed * 1000

					base_payload = {
						**imgs0,
						"q_t": obs0["q"],
						"q_prev": meta["q_prev"],
						"prev_action": meta["prev_action"],
						"gripper_cmd": float(obs0["gripper_cmd"]),
						"segment_frame": 0,
						"noise_seed": noise_seed,
					}
					res_g = pred.predict({**base_payload, "task": make_sort_task("green", ood=ood)})
					res_p = pred.predict({**base_payload, "task": make_sort_task("pink", ood=ood)})
					chunk_g = np.asarray(res_g["actions"], dtype=np.float64)
					chunk_p = np.asarray(res_p["actions"], dtype=np.float64)

					if idx < 12:
						res_g2 = pred.predict({**base_payload, "task": make_sort_task("green", ood=ood)})
						chunk_g2 = np.asarray(res_g2["actions"], dtype=np.float64)
						aa_control_diffs.append(float(np.max(np.abs(chunk_g - chunk_g2))))

					k50 = _eval_horizon_step(kin, p0, u_g, u_p, chunk_g, chunk_p, len(chunk_g) - 1)
					k10 = _eval_horizon_step(kin, p0, u_g, u_p, chunk_g, chunk_p, min(9, len(chunk_g) - 1))
					act_diff = float(np.max(np.abs(chunk_g - chunk_p)))
					rows.append(
						{
							"index": idx,
							"seed": seed,
							"near_plate": meta["actual_near_plate"],
							"green_on_left": bool(meta["green_on_left"]),
							"action_max_abs_diff_rad": round(act_diff, 6),
							"end_step_green": int(res_g["predicted_end_step"]),
							"end_step_pink": int(res_p["predicted_end_step"]),
							"k50": k50,
							"k10": k10,
						}
					)
				finally:
					close_twin(twin)
	finally:
		if hasattr(scorer, "close"):
			scorer.close()

	n = len(rows)
	sep_50 = sum(1 for r in rows if r["k50"]["separated"])
	sep_10 = sum(1 for r in rows if r["k10"]["separated"])
	lo50, hi50 = wilson_ci(sep_50, n)
	lo10, hi10 = wilson_ci(sep_10, n)

	by_near: dict[str, Any] = {}
	for np_val in ("green", "pink"):
		sub = [r for r in rows if r["near_plate"] == np_val]
		s50 = sum(1 for r in sub if r["k50"]["separated"])
		by_near[np_val] = {"n": len(sub), "k50_separated": s50, "k50_rate": round(s50 / len(sub), 4) if sub else 0.0}

	summary = {
		"name": name,
		"n_layouts": n,
		"ood_phrasing": ood,
		"k50_separated": sep_50,
		"k50_separation_rate": round(sep_50 / n, 4) if n else 0.0,
		"k50_wilson_95": [round(lo50, 4), round(hi50, 4)],
		"k50_sep_mm_median": round(float(np.median([r["k50"]["sep_mm"] for r in rows])), 2),
		"k50_sep_mm_mean": round(float(np.mean([r["k50"]["sep_mm"] for r in rows])), 2),
		"k10_separated": sep_10,
		"k10_separation_rate": round(sep_10 / n, 4) if n else 0.0,
		"k10_wilson_95": [round(lo10, 4), round(hi10, 4)],
		"k10_sep_mm_median": round(float(np.median([r["k10"]["sep_mm"] for r in rows])), 2),
		"action_max_abs_diff_rad_median": round(float(np.median([r["action_max_abs_diff_rad"] for r in rows])), 5),
		"aa_control_max_abs_diff_rad": round(max(aa_control_diffs), 6) if aa_control_diffs else None,
		"by_near_plate": by_near,
		"wall_s": round(time.perf_counter() - t0, 1),
	}
	out_path.parent.mkdir(parents=True, exist_ok=True)
	out_path.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2) + "\n", encoding="utf-8")
	print(json.dumps(summary, indent=2))
	return summary


def main(argv: list[str] | None = None) -> int:
	p = argparse.ArgumentParser(description=__doc__)
	p.add_argument("--name", required=True)
	src = p.add_mutually_exclusive_group(required=True)
	src.add_argument("--ckpt", type=Path)
	src.add_argument("--init-from", type=str)
	p.add_argument("--normalizer", type=Path, default=None)
	p.add_argument("--init-seed", type=int, default=20261202)
	p.add_argument("--scratch-root", type=Path, default=DEFAULT_SCRATCH_ROOT)
	p.add_argument("--starts-root", type=Path, default=None)
	p.add_argument("--detector", type=Path, default=DEFAULT_DETECTOR)
	p.add_argument("--out", type=Path, required=True)
	p.add_argument("--ood", action="store_true")
	args = p.parse_args(argv)

	starts_root = args.starts_root if args.starts_root is not None else (args.scratch_root / "starts/dev128")
	run_openloop_diag(
		starts_root=starts_root,
		detector=args.detector,
		out_path=args.out,
		name=args.name,
		ckpt=args.ckpt,
		init_from=args.init_from,
		normalizer=args.normalizer,
		init_seed=args.init_seed,
		ood=args.ood,
		log_dir=args.out.parent / f"server_ol_{args.name}",
	)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
