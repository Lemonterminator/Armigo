"""Isaac RTX HSV bands for the v3 bowl palette (v3 Task 3b): render v3 cases, measure each bowl's pixels, derive bands.

``collect`` renders the top camera of v3 cases on the Isaac bridge (clutter and extra bowls removed: the bridge does
not build them) and keeps, per bowl slot, the OpenCV HSV of the pixels on the plate (truth geometry: within 0.8 bowl
radius of its centre, below the rim, away from the brick), plus table pixels as the background reference. ``derive``
pools them per palette colour and writes the bands (``agent/perception.py`` format) with their hit rates on the
colour's own pixels, the other colours' pixels and the table.

	PYTHONPATH=src python scripts/isaac/calibrate_bowl_bands.py collect --out F:/scratch/isaac-bands --seed0 4300001 --n 60
	PYTHONPATH=src python scripts/isaac/calibrate_bowl_bands.py derive --out F:/scratch/isaac-bands
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
	sys.path.insert(0, str(ROOT / "src"))

GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])  # OpenGL camera (y up, z back) -> OpenCV camera (y down, z forward)
SAMPLES_PER_SLOT = 4000
TABLE_SAMPLES = 4000


def case_of(seed: int, split: str) -> list:
	return [seed, bool(seed % 2), seed % 6, {"scene": "v3", "split": split, "cameras": "drift", "oracle": "bowls"}]


def plate_masks(points: np.ndarray, layout, bowl_r: float) -> tuple[dict[str, np.ndarray], np.ndarray]:
	"""Per-slot pixel masks of the plate floor and wall below the rim, and a table mask, from world points."""
	x, y, z = points[..., 0], points[..., 1], points[..., 2]
	finite = np.isfinite(points).all(axis=-1)
	bx, by = float(layout.brick_xy[0]), float(layout.brick_xy[1])
	off_brick = np.hypot(x - bx, y - by) > 0.045
	masks = {}
	far_from_bowls = np.ones_like(finite)
	for slot in ("green", "pink"):
		cx, cy = (float(v) for v in getattr(layout, slot))
		d = np.hypot(x - cx, y - cy)
		masks[slot] = finite & off_brick & (d < 0.8 * bowl_r) & (z < 0.03)
		far_from_bowls &= d > bowl_r + 0.02
	r = np.hypot(x, y)
	table = finite & off_brick & far_from_bowls & (np.abs(z) < 0.004) & (r > 0.10) & (r < 0.45)
	return masks, table


def _sample(a: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
	return a if len(a) <= n else a[rng.choice(len(a), n, replace=False)]


def collect(args) -> int:
	import cv2

	from digital_twin_armigo.agent.perception import depth_points
	from digital_twin_armigo.agent.twin_mujoco import sample_case
	from digital_twin_armigo.core.constants import BOWL_R, SO101_MJCF_DIR
	from digital_twin_armigo.isaac_bridge import IsaacBridge
	from digital_twin_armigo.isaac_bridge.mirror import IsaacMirrorCell
	from digital_twin_armigo.core.physics import load_physics_spec

	out: Path = args.out
	(out / "samples").mkdir(parents=True, exist_ok=True)
	(out / "png").mkdir(exist_ok=True)
	rng = np.random.default_rng(0)
	spec = load_physics_spec()
	index = out / "index.jsonl"
	done = set()
	if index.exists():
		done = {json.loads(ln)["seed"] for ln in index.read_text(encoding="utf-8").splitlines() if ln.strip()}
	with IsaacBridge(log_dir=out / "isaac-logs") as bridge, index.open("a", encoding="utf-8") as fh:
		for seed in range(args.seed0, args.seed0 + args.n):
			if seed in done:
				continue
			t0 = time.perf_counter()
			lay = dataclasses.replace(sample_case(*case_of(seed, args.split)), clutter=[], extra_bowls=[])
			cell = IsaacMirrorCell(lay, SO101_MJCF_DIR, physics=spec, bridge=bridge, render_enabled=False)
			try:
				r = bridge.render("top", depth=True)
			finally:
				cell.close()
			rgb = np.asarray(r["rgb"], dtype=np.uint8)
			depth = np.asarray(r["depth"], dtype=np.float64)
			c = r["intrinsics"]
			k = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]], dtype=np.float64)
			pts = depth_points(np.where(np.isfinite(depth) & (depth > 0), depth, np.nan), k, r["cam_pose"] @ GL_TO_CV)
			masks, table = plate_masks(pts, lay, BOWL_R)
			hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
			arrays = {"table": _sample(hsv[table], TABLE_SAMPLES, rng)}
			row = {
				"seed": seed,
				"light_level": float(lay.light_level),
				"table_rgb": [float(v) for v in lay.table_rgb],
				"table_px": int(table.sum()),
				"slots": {},
			}
			for slot, m in masks.items():
				arrays[slot] = _sample(hsv[m], SAMPLES_PER_SLOT, rng)
				row["slots"][slot] = {
					"colour": lay.bowl_names[slot],
					"rgb": [float(v) for v in lay.bowl_rgb[slot]],
					"px": int(m.sum()),
				}
			np.savez_compressed(out / "samples" / f"{seed}.npz", **arrays)
			if seed < args.seed0 + args.png:
				cv2.imwrite(str(out / "png" / f"{seed}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
			row["seconds"] = round(time.perf_counter() - t0, 1)
			fh.write(json.dumps(row) + "\n")
			fh.flush()
			print(
				f"[bands] {seed} {row['seconds']}s "
				+ " ".join(f"{s}={v['colour']}:{v['px']}px" for s, v in row["slots"].items()),
				flush=True,
			)
	return 0


def _hue_dev(h: np.ndarray, centre: float) -> np.ndarray:
	"""Signed OpenCV hue difference (units of 2 degrees, range -90..90)."""
	return (h.astype(np.float64) - centre + 90.0) % 180.0 - 90.0


def _circ_median(h: np.ndarray) -> float:
	ang = h.astype(np.float64) * (np.pi / 90.0)
	mean = float(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) * (90.0 / np.pi) % 180.0
	return float((mean + np.median(_hue_dev(h, mean))) % 180.0)


def in_band(hsv: np.ndarray, band) -> np.ndarray:
	"""``agent/perception.py`` band semantics on (n, 3) OpenCV HSV pixels."""
	lo, hi, p3, p4 = band
	h, s, v = hsv[:, 0].astype(int), hsv[:, 1].astype(int), hsv[:, 2].astype(int)
	if lo == -1:  # white: S < s_max and V > v_min
		return (s < p3) & (v > p4)
	if lo == -2:  # black: S <= s_max and V < v_max
		return (s <= p3) & (v < p4)
	hue = (h >= lo) & (h <= hi) if lo <= hi else (h >= lo) | (h <= hi)
	return hue & (s >= p3) & (v >= p4)


def band_from_pixels(colour: str, px: np.ndarray, table: np.ndarray) -> tuple[int, int, int, int]:
	"""A band that keeps ~99 % of the colour's pixels, as tight as that allows."""
	h, s, v = px[:, 0], px[:, 1].astype(float), px[:, 2].astype(float)
	if colour == "white":
		return (-1, -1, int(min(255, np.percentile(s, 99.5) + 8)), int(max(0, np.percentile(v, 0.5) - 8)))
	if colour == "black":
		return (-2, -2, 255, int(min(255, np.percentile(v, 99.5) + 8)))
	centre = _circ_median(h)
	dev = np.abs(_hue_dev(h, centre))
	half = max(7.0, float(np.percentile(dev, 99.5)) + 2.0)  # OpenCV units: >= 14 degrees, as the MuJoCo rule
	lo, hi = int(np.floor(centre - half)) % 180, int(np.ceil(centre + half)) % 180
	smin = int(max(8, np.percentile(s, 0.5) - 6))
	vmin = int(max(20, np.percentile(v, 0.5) - 10))
	return (lo, hi, smin, vmin)


def derive(args) -> int:
	out: Path = args.out
	rows = [json.loads(ln) for ln in (out / "index.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
	by_colour: dict[str, list[np.ndarray]] = {}
	tables = []
	for row in rows:
		with np.load(out / "samples" / f"{row['seed']}.npz") as z:
			tables.append(z["table"])
			for slot, info in row["slots"].items():
				if info["px"] >= args.min_px:
					by_colour.setdefault(info["colour"], []).append(z[slot])
	table = np.concatenate(tables) if tables else np.zeros((0, 3), np.uint8)
	pooled = {c: np.concatenate(v) for c, v in by_colour.items()}
	bands = {c: band_from_pixels(c, px, table) for c, px in sorted(pooled.items())}
	report = {"n_cases": len(rows), "bands": {}, "table_px": len(table)}
	for c, band in bands.items():
		own = float(in_band(pooled[c], band).mean())
		others = {o: round(float(in_band(px, band).mean()), 4) for o, px in pooled.items() if o != c}
		report["bands"][c] = {
			"band": list(band),
			"bowls": len(by_colour[c]),
			"own_hit": round(own, 4),
			"table_hit": round(float(in_band(table, band).mean()), 4) if len(table) else None,
			"max_other_hit": max(others.values()) if others else 0.0,
			"other_hit": others,
			"hsv_median": [int(x) for x in np.median(pooled[c], axis=0)],
		}
	(out / "bands.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
	for c, r in report["bands"].items():
		print(
			f"{c:7s} band={tuple(r['band'])} bowls={r['bowls']} own={r['own_hit']:.3f} table={r['table_hit']}"
			f" max_other={r['max_other_hit']:.3f} median_hsv={r['hsv_median']}"
		)
	return 0


def main(argv: list[str] | None = None) -> int:
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	sub = ap.add_subparsers(dest="cmd", required=True)
	c = sub.add_parser("collect")
	c.add_argument("--out", type=Path, required=True)
	c.add_argument("--seed0", type=int, default=4300001)
	c.add_argument("--n", type=int, default=60)
	c.add_argument("--split", default="train")
	c.add_argument("--png", type=int, default=8, help="save the top image of the first N cases")
	d = sub.add_parser("derive")
	d.add_argument("--out", type=Path, required=True)
	d.add_argument("--min-px", type=int, default=800, help="skip bowl slots with fewer plate pixels (occluded)")
	a = ap.parse_args(argv)
	return collect(a) if a.cmd == "collect" else derive(a)


if __name__ == "__main__":
	raise SystemExit(main())
