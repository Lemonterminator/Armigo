"""Diagnose top-view brick mislocalisation from ``topview_misloc_dump.py`` dumps, and test candidate blob rules.

Re-runs the blob stage of :func:`~digital_twin_armigo.agent.perception.locate_brick` on each dumped depth image while
keeping each point's pixel, so every connected blob can be named by the MuJoCo segmentation (which body its pixels
belong to). Writes ``<out>/blobs.jsonl`` (all blobs per case), ``<out>/causes.json`` and figures under
``<out>/fig/`` for the bad cases. The candidate rules (``--rules``) re-run ``locate_brick`` itself on a depth image
with every point outside the chosen blob masked out, so the size, yaw and occlusion stages stay the production code.

	PYTHONPATH=src python scripts/vla/topview_misloc_analyse.py --out C:/scratch/reverse-act/topview-misloc
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
	sys.path.insert(0, str(ROOT / "src"))

from digital_twin_armigo.agent import perception as P
from digital_twin_armigo.core.constants import BOWL_R


def body_class(name: str, brick_name: str) -> str:
	n = name.lower()
	if name == brick_name:
		return "brick"
	if "clutter" in n:
		return "clutter"
	if "bowl" in n:
		return "bowl"
	if "distract" in n:
		return "distractor"
	if n in ("world", "table") or "table" in n or n.startswith("body0"):
		return "table"
	return f"other:{name}"


def blobs(d: dict, bowls=None) -> tuple[list[dict], dict]:
	"""Every connected blob ``locate_brick`` would see in the dump ``d``, largest first, with the bodies under it."""
	import cv2

	depth, k, w2c = d["depth"].astype(np.float64), d["cam_k"], d["cam_est"]
	h, w = depth.shape
	pts = P.depth_points(depth, k, w2c).reshape(-1, 3)
	pix = np.arange(h * w)
	ok = np.isfinite(pts).all(axis=1)
	pts, pix = pts[ok], pix[ok]
	r = np.hypot(pts[:, 0], pts[:, 1])
	area = (r > P.REACH_M[0]) & (r < 0.45)
	for bx, by in d["bowls"] if bowls is None else bowls:
		area &= np.hypot(pts[:, 0] - bx, pts[:, 1] - by) > BOWL_R + P.BOWL_MARGIN_M
	plane = P.table_plane(pts[area & (np.abs(pts[:, 2]) < P.TABLE_BAND_M)])
	keep = area & (r < P.REACH_M[1])
	p, px = pts[keep].copy(), pix[keep]
	p[:, 2] -= p[:, :2] @ plane[:2] + plane[2]
	sel = (p[:, 2] > P.MIN_HEIGHT_M) & (p[:, 2] < P.MAX_HEIGHT_M)
	p, px = p[sel], px[sel]
	info = {"plane": plane.tolist(), "n_points": len(p)}
	if len(p) < P.MIN_TOP_POINTS:
		return [], info
	lo = p[:, :2].min(axis=0) - 0.005
	cells = np.floor((p[:, :2] - lo) / P.GRID_M).astype(int)
	shape = cells.max(axis=0) + 6
	occ = np.zeros((shape[1], shape[0]), np.uint8)
	occ[cells[:, 1], cells[:, 0]] = 255
	occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
	n, labels, stats, _ = cv2.connectedComponentsWithStats(occ, connectivity=8)
	lab = labels[cells[:, 1], cells[:, 0]]
	names = [str(s) for s in d["body_names"]]
	brick_name = names[int(d["brick_body"])]
	seg = d["seg_body"].reshape(-1)
	rgb = d["rgb"].reshape(-1, 3).astype(np.float64)
	out = []
	true_xy = d["brick_pos"][:2]
	for i in range(1, n):
		m = lab == i
		if not m.any():
			continue
		bodies = seg[px[m]]
		cls = [body_class(names[b], brick_name) if b >= 0 else "none" for b in bodies]
		u, c = np.unique(cls, return_counts=True)
		frac = {str(a): round(float(b) / len(cls), 3) for a, b in zip(u, c)}
		bp = p[m]
		hsv = _hsv(rgb[px[m]].mean(axis=0))
		(_, _), (rw, rh), _ = cv2.minAreaRect(bp[:, :2].astype(np.float32))
		out.append(
			{
				"label": i,
				"cell_area": int(stats[i, cv2.CC_STAT_AREA]),
				"points": int(m.sum()),
				"classes": frac,
				"major": str(u[np.argmax(c)]),
				"centre_xy": bp[:, :2].mean(axis=0).round(4).tolist(),
				"dist_true_mm": round(float(np.linalg.norm(bp[:, :2].mean(axis=0) - true_xy) * 1000), 1),
				"z90_mm": round(float(np.percentile(bp[:, 2], 90) * 1000), 1),
				"r_min": round(float(np.hypot(bp[:, 0], bp[:, 1]).min()), 4),
				"r_max": round(float(np.hypot(bp[:, 0], bp[:, 1]).max()), 4),
				"touches_reach_edge": bool(np.hypot(bp[:, 0], bp[:, 1]).max() > P.REACH_M[1] - 0.003),
				"extent_mm": (np.ptp(bp[:, :2], axis=0) * 1000).round(1).tolist(),
				"rect_long_mm": round(float(max(rw, rh)) * 1000, 1),
				"rect_short_mm": round(float(min(rw, rh)) * 1000, 1),
				"hsv": hsv,
				"pix": px[m],
			}
		)
	out.sort(key=lambda b: -b["cell_area"])
	return out, info


def _hsv(rgb: np.ndarray) -> list[float]:
	import colorsys

	h, s, v = colorsys.rgb_to_hsv(*(np.clip(rgb, 0, 255) / 255.0))
	return [round(h * 360, 1), round(s, 3), round(v, 3)]


def load(out: Path, seed: int) -> dict:
	z = np.load(out / "dump" / f"{seed}.npz")
	return {k: z[k] for k in z.files}


def locate_in(d: dict, pix: np.ndarray | None, bowls=None):
	"""``locate_brick`` on the dumped depth, with every pixel outside ``pix`` pushed onto the table plane's far side
	(set to NaN depth ⇒ dropped) when ``pix`` is given. The table plane is fitted on all pixels first, as in
	production, by keeping the table pixels (those below MIN_HEIGHT) untouched."""
	depth = d["depth"].astype(np.float64)
	bowls = [tuple(b) for b in (d["bowls"] if bowls is None else bowls)]
	if pix is None:
		return P.locate_brick(depth, d["cam_k"], d["cam_est"], bowls)
	# keep table pixels (they feed the plane fit) and the chosen blob; drop every other raised pixel
	raised = d["_raised"]
	mask = raised.copy()
	mask[pix] = False
	dd = depth.reshape(-1).copy()
	dd[mask] = np.nan
	return P.locate_brick(dd.reshape(depth.shape), d["cam_k"], d["cam_est"], bowls)


MAX_BLOB_LONG_M = 0.08  # a 2x4 Duplo's blob, top face and visible sides, measured at most 69 mm long here


def seen_bowls(d: dict) -> np.ndarray:
	"""Bowl centres as perceived in the estimated camera frame, the oracle's where the colour search failed."""
	seen = d["bowls_seen"]
	return np.where(np.isfinite(seen), seen, d["bowls"])


def oracle_in_est_frame(d: dict) -> np.ndarray:
	"""Reference only (not deployable): the oracle bowl centres moved into the estimated camera frame, at rim
	height, by the true camera error."""
	move = d["cam_est"] @ np.linalg.inv(d["cam_true"])
	xyz = np.column_stack([d["bowls"], np.full(len(d["bowls"]), 0.022), np.ones(len(d["bowls"]))])
	return (xyz @ move.T)[:, :2]


def rule(d: dict, name: str):
	"""The estimate of candidate rule ``name`` on dump ``d``."""
	bowls = None
	if name in ("seen_bowls", "seen_bowls+shape"):
		bowls = seen_bowls(d)
	elif name == "ref_oracle_est_frame":
		bowls = oracle_in_est_frame(d)
	if name in ("baseline", "seen_bowls", "ref_oracle_est_frame"):
		return locate_in(d, None, bowls)
	bl, _ = blobs(d, bowls)
	d["_raised"] = raised_pixels(d, bl)
	ok = [b for b in bl if b["rect_long_mm"] <= MAX_BLOB_LONG_M * 1000]
	if not ok:
		return locate_in(d, None, bowls)  # nothing brick-sized: fall back to the production choice
	return locate_in(d, ok[0]["pix"], bowls)


RULES = ("baseline", "shape", "seen_bowls", "seen_bowls+shape", "ref_oracle_est_frame")


def raised_pixels(d: dict, bl: list[dict]) -> np.ndarray:
	m = np.zeros(d["depth"].size, bool)
	for b in bl:
		m[b["pix"]] = True
	return m


def err_of(d: dict, est) -> tuple[float, bool]:
	if est is None:
		return float("nan"), False
	return (
		float(np.linalg.norm(est.pos[:2] - d["brick_pos"][:2]) * 1000),
		bool(np.allclose(est.size, d["brick_size"])),
	)


def figure(out: Path, seed: int, d: dict, bl: list[dict], cause: str) -> None:
	import cv2

	depth = d["depth"]
	h, w = depth.shape
	k, cam_true, cam_est = d["cam_k"], d["cam_true"], d["cam_est"]

	def proj(xyz, w2c):
		c2w = np.linalg.inv(w2c)
		c = c2w[:3, :3] @ np.asarray(xyz) + c2w[:3, 3]
		return round(float(c[0] / c[2] * k[0, 0] + k[0, 2])), round(float(c[1] / c[2] * k[1, 1] + k[1, 2]))

	rgb = cv2.cvtColor(d["rgb"], cv2.COLOR_RGB2BGR).copy()
	dn = np.nan_to_num(depth, nan=0)
	lo, hi = np.percentile(dn[dn > 0], [2, 98])
	dimg = cv2.applyColorMap((np.clip((dn - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
	diff = d["baseline"].astype(np.float64) - depth  # positive: nearer than the empty-bowl reference
	mimg = np.zeros((h, w, 3), np.uint8)
	mimg[diff > 0.006] = (255, 255, 255)
	colours = [(0, 0, 255), (0, 165, 255), (255, 0, 255), (255, 255, 0)]
	for j, b in enumerate(bl[:4]):
		ys, xs = np.divmod(b["pix"], w)
		for img in (rgb, dimg, mimg):
			img[ys, xs] = (0.5 * img[ys, xs] + 0.5 * np.array(colours[j])).astype(np.uint8)
	true_uv = proj(d["brick_pos"], cam_true)  # where the brick really is in the image
	est_uv = proj(d["est_pos"], cam_est) if np.isfinite(d["est_pos"]).all() else None
	for img in (rgb, dimg, mimg):
		cv2.drawMarker(img, true_uv, (0, 255, 0), cv2.MARKER_CROSS, 30, 2)
		if est_uv is not None:
			cv2.drawMarker(img, est_uv, (0, 0, 255), cv2.MARKER_TILTED_CROSS, 30, 2)
	panel = np.hstack([rgb, dimg, mimg])
	cv2.putText(panel, f"{seed} {cause}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
	cv2.putText(
		panel,
		"green +: true brick  red x: perceived  red/orange/mag/cyan: blobs 1-4",
		(10, h - 12),
		cv2.FONT_HERSHEY_SIMPLEX,
		0.6,
		(255, 255, 255),
		1,
	)
	(out / "fig").mkdir(exist_ok=True)
	cv2.imwrite(str(out / "fig" / f"{seed}.png"), panel)


def eval_rules(a) -> int:
	res = []
	for seed in range(a.seed0, a.seed0 + a.n):
		d = load(a.out, seed)
		row = {"seed": seed}
		for name in RULES:
			e, ok = err_of(d, rule(d, name))
			row[name] = {"err_mm": round(e, 2), "size_ok": ok}
		res.append(row)
		print(seed, {k: (v["err_mm"], v["size_ok"]) for k, v in row.items() if k != "seed"})
	with (a.out / "rules.jsonl").open("w", encoding="utf-8") as fh:
		for r in res:
			fh.write(json.dumps(r) + "\n")
	base = {r["seed"]: r["baseline"] for r in res}
	bad = {s for s, v in base.items() if v["err_mm"] > 100 or not v["size_ok"]}
	summary = {"n": len(res), "bad_seeds": sorted(bad)}
	for name in RULES:
		e = np.array([r[name]["err_mm"] for r in res])
		ok = np.array([r[name]["size_ok"] for r in res])
		good = np.array([r["seed"] not in bad for r in res])
		be = np.array([base[r["seed"]]["err_mm"] for r in res])
		summary[name] = {
			"gt100mm": int(np.sum(~(e <= 100))),
			"size_wrong": int(np.sum(~ok)),
			"bad17_fixed_lt100_size_ok": int(np.sum((~good) & (e <= 100) & ok)),
			"median_err_mm_all": round(float(np.nanmedian(e)), 2),
			"median_err_mm_good43": round(float(np.nanmedian(e[good])), 2),
			"median_err_mm_bad17": round(float(np.nanmedian(e[~good])), 2),
			"good43_worse_gt1mm": [r["seed"] for r, g, x, y in zip(res, good, e, be) if g and not (x <= y + 1.0)],
			"good43_size_lost": [r["seed"] for r, g in zip(res, good) if g and not r[name]["size_ok"]],
			"good43_max_change_mm": round(float(np.nanmax(np.abs(e[good] - be[good]))), 3),
		}
	(a.out / "rules_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
	print(json.dumps(summary, indent=2))
	return 0


def main(argv: list[str] | None = None) -> int:
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("--out", type=Path, required=True)
	ap.add_argument("--seed0", type=int, default=3001201)
	ap.add_argument("--n", type=int, default=60)
	ap.add_argument("--rules", action="store_true", help="evaluate the candidate rules instead")
	a = ap.parse_args(argv)
	if a.rules:
		return eval_rules(a)
	rows = []
	with (a.out / "blobs.jsonl").open("w", encoding="utf-8") as fh:
		for seed in range(a.seed0, a.seed0 + a.n):
			d = load(a.out, seed)
			bl, info = blobs(d)
			e0, s0 = err_of(d, locate_in(d, None))
			row = {"seed": seed, "err_mm": round(e0, 1), "size_ok": s0, "plane": info["plane"]}
			row["blobs"] = [{k: v for k, v in b.items() if k != "pix"} for b in bl]
			fh.write(json.dumps(row) + "\n")
			rows.append(row)
			bad = e0 > 100 or not s0
			if bad:
				figure(a.out, seed, d, bl, f"err {e0:.0f} mm size_ok={s0}")
			print(seed, round(e0, 1), s0, [(b["major"], b["cell_area"], b["dist_true_mm"]) for b in row["blobs"][:4]])
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
