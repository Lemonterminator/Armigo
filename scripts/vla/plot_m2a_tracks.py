"""Representative M2a shift trajectories: jaw (TCP) offset from the brick along the shift direction vs frame, per arm.

Needs matplotlib (any env). ``python scripts/vla/plot_m2a_tracks.py ROOT OUT.png SEED [SEED ...] [--arms open,live,...]``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(root: Path, cond: str, arm: str, seed: int) -> dict | None:
	f = root / cond / arm / "results.jsonl"
	if not f.exists():
		return None
	for line in f.read_text(encoding="utf-8").splitlines():
		if line.strip():
			r = json.loads(line)
			if int(r["case"][0]) == seed:
				return r
	return None


def main() -> int:
	ap = argparse.ArgumentParser()
	ap.add_argument("root", type=Path)
	ap.add_argument("out", type=Path)
	ap.add_argument("seeds", type=int, nargs="+")
	ap.add_argument("--arms", default="open,w2s,w2a,live,live-nr10,frozen_approach")
	ap.add_argument("--condition", default="shift")
	a = ap.parse_args()
	arms = a.arms.split(",")
	fig, axes = plt.subplots(1, len(a.seeds), figsize=(5.2 * len(a.seeds), 3.8), squeeze=False)
	colors = dict(zip(arms, ["#555555", "#1f77b4", "#17becf", "#d62728", "#ff7f0e", "#9467bd"], strict=False))
	for ax, seed in zip(axes[0], a.seeds, strict=True):
		for arm in arms:
			r = load(a.root, a.condition, arm, seed)
			if r is None or not r.get("track"):
				continue
			h, sh = r.get("handoff") or {}, r.get("shift") or {}
			g0 = h.get("grasp_start")
			u = np.asarray(r["plan"]["offset_mm"], dtype=np.float64)
			u = u / max(np.linalg.norm(u), 1e-9)
			t = np.array([row[0] for row in r["track"]], dtype=np.float64) - (g0 or 0)
			tcp = np.array([row[2:4] for row in r["track"]])
			brick = np.array([row[5:7] for row in r["track"]])
			off = (tcp - brick) @ u * 1000  # jaw centre minus brick centre, along the shift direction (mm)
			ok = (h or {}).get("stable_handoff")
			ax.plot(
				t, off, color=colors.get(arm), lw=1.4, ls="-" if ok else "--", label=f"{arm} {'ok' if ok else 'fail'}"
			)
			if h.get("first_close_cmd") is not None:
				ax.plot(h["first_close_cmd"], np.interp(h["first_close_cmd"], t, off), "o", color=colors.get(arm), ms=4)
			if sh.get("fire_frame") is not None and arm == arms[0]:
				ax.axvline(sh["fire_frame"] - g0, color="k", lw=0.8, ls=":")
		ax.axhline(0, color="k", lw=0.5)
		ax.set_xlim(0, 200)
		ax.set_ylim(-12, 6)
		ax.set_title(f"{a.condition} seed {seed}")
		ax.set_xlabel("frames from grasp start (dotted: shift; dot: close command)")
		ax.set_ylabel("jaw - brick along shift (mm)")
		ax.legend(fontsize=7, loc="lower right")
	fig.tight_layout()
	a.out.parent.mkdir(parents=True, exist_ok=True)
	fig.savefig(a.out, dpi=130)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
