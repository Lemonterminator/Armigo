#!/usr/bin/env python
"""Pre-training label gate for SmolVLA sort DAgger corrections: READY-aligned TCP profile vs the BC demos.

The r1/r1b/r1c corrections lowered success because their labels did not match the demos' approach and READY timing
(docs/vla/SMOLVLA_SORT_OVERNIGHT_2026-12-04.md §3; r1c descended at 12 mm/s and only signalled READY once fully
settled). This script computes, per episode, the observed TCP (forward kinematics of ``q_t``) aligned at the READY
frame and compares the corrections with the demos. The gate passes only if the corrections' medians fall inside the
demos' p10-p90 band (slightly widened) on: vertical speed at READY, peak descent speed in the last 30 frames,
horizontal speed 10 frames before READY, and the length of the final descent.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
	sys.path.insert(0, str(ROOT / "src"))

FPS = 30.0
LAGS = (0, 5, 10, 20, 30, 45, 60)


def final_descent_frames(vz: np.ndarray, thresh: float = -0.005) -> int:
	"""Length of the last run of frames with vz < ``thresh`` ending at (or just before) the last frame."""
	k = 0
	for x in (vz < thresh)[::-1]:
		if not x and k > 0:
			break
		k += int(x)
	return k


def episode_profile(tcp: np.ndarray, ready_frame: int) -> dict[str, float]:
	"""READY-aligned profile from the observed TCP positions (n, 3) of one episode."""
	v = np.vstack([np.zeros(3), np.diff(tcp, axis=0) * FPS])
	r = min(int(ready_frame), len(tcp) - 1)
	out: dict[str, float] = {"n": float(len(tcp)), "ready_frame": float(r)}
	for lag in LAGS:
		i = r - lag
		if i >= 0:
			out[f"dz{lag}"] = float(tcp[i, 2] - tcp[r, 2])
			out[f"vz{lag}"] = float(v[i, 2])
			out[f"vh{lag}"] = float(np.linalg.norm(v[i, :2]))
	w = v[max(0, r - 30) : r + 1, 2]
	out["peak_descent_last30"] = float(-w.min()) if len(w) else 0.0
	out["z_drop_total"] = float(tcp[: r + 1, 2].max() - tcp[r, 2])
	out["descent_frames"] = float(final_descent_frames(v[: r + 1, 2]))
	out["near_end_share"] = float(min(51, r + 1) / len(tcp))
	out["climb_first30"] = float(max(0.0, tcp[:31, 2].max() - tcp[0, 2]))
	return out


def summarize(rows: list[dict[str, float]]) -> dict[str, list[float]]:
	keys = sorted({k for r in rows for k in r})
	out = {}
	for k in keys:
		vals = np.array([r[k] for r in rows if k in r], dtype=float)
		out[k] = [round(float(np.percentile(vals, q)), 5) for q in (10, 50, 90)]
	return out


GATE_KEYS = ("vz0", "peak_descent_last30", "vh10", "descent_frames")


def gate(
	demo: dict[str, list[float]],
	corr: dict[str, list[float]],
	climbs: list[float] | None = None,
	widen: float = 0.25,
) -> dict[str, Any]:
	"""Correction median inside the demo p10-p90 band widened by ``widen`` x its width on each side; and no climb
	at takeover (r1 climbed to transit height): median climb in the first 30 frames <= 5 mm, <= 10% above 20 mm."""
	checks = {}
	if climbs is not None:
		a = np.asarray(climbs, dtype=float)
		med, big = float(np.median(a)), float(np.mean(a > 0.020))
		checks["climb_first30"] = {"median": round(med, 5), "frac_gt_20mm": round(big, 4), "pass": bool(med <= 0.005 and big <= 0.10)}
	for k in GATE_KEYS:
		lo, _, hi = demo[k]
		w = (hi - lo) * widen
		m = corr[k][1]
		checks[k] = {"demo_band": [round(lo - w, 5), round(hi + w, 5)], "median": m, "pass": bool(lo - w <= m <= hi + w)}
	return {"checks": checks, "pass": all(c["pass"] for c in checks.values())}


def main(argv: list[str] | None = None) -> int:
	p = argparse.ArgumentParser(description=__doc__)
	p.add_argument("--demos", type=Path, required=True, help="BC demo dataset dir (ep_XXXX)")
	p.add_argument("--corrections", type=Path, nargs="+", required=True)
	p.add_argument("--demo-stride", type=int, default=4)
	p.add_argument("--start-dir", type=Path, required=True, help="any held start (only used to build the kinematics)")
	p.add_argument("--out", type=Path, required=True)
	args = p.parse_args(argv)

	from digital_twin_armigo.inspection.scorer import default_sup_scorer
	from digital_twin_armigo.vla.sort_carry import DEFAULT_DETECTOR, close_twin, restore_held_start

	twin, _ = restore_held_start(args.start_dir, default_sup_scorer(DEFAULT_DETECTOR), Path(tempfile.mkdtemp()) / "r", video=False)
	kin = twin.expert.kin

	def load(d: Path, stride: int = 1) -> list[dict[str, float]]:
		eps = sorted(x for x in d.iterdir() if (x / "meta.json").is_file())[::stride]
		rows = []
		for e in eps:
			m = json.loads((e / "meta.json").read_text(encoding="utf-8"))
			q = np.load(e / "arrays.npz")["q_t"].astype(np.float64)
			tcp = np.array([kin.site_pose(x)[0] for x in q])
			rows.append(episode_profile(tcp, int(m["ready_frame"])))
		return rows

	try:
		demo = summarize(load(args.demos, args.demo_stride))
		res: dict[str, Any] = {"demos": {"path": str(args.demos), "profile": demo}, "corrections": {}}
		ok = True
		for c in args.corrections:
			rows = load(c)
			s = summarize(rows)
			g = gate(demo, s, climbs=[r["climb_first30"] for r in rows])
			ok = ok and g["pass"]
			res["corrections"][c.name] = {"path": str(c), "profile": s, "gate": g}
	finally:
		close_twin(twin)
	res["pass"] = ok
	args.out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
	for name, r in res["corrections"].items():
		print(name, "PASS" if r["gate"]["pass"] else "FAIL")
		for k, c in r["gate"]["checks"].items():
			extra = f"band {c['demo_band']}" if "demo_band" in c else f"frac>20mm {c['frac_gt_20mm']}"
			print(f"  {k:22s} median {c['median']:+.4f} {extra} {'ok' if c['pass'] else 'X'}")
	return 0 if ok else 3


if __name__ == "__main__":
	raise SystemExit(main())
