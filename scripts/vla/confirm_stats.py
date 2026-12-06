"""Pre-registered statistics of the dev confirmation (results/act_grasp_speedacc_2026-11-29/confirm/PREREG.md).

Paired success difference A - B with an exact McNemar p and a Newcombe (1998, method 10) score interval; paired
hand-off-time ratio A/B on common successes with a layout bootstrap.

	python scripts/vla/confirm_stats.py results/act_grasp_speedacc_2026-11-29/confirm/per_layout.csv
"""

from __future__ import annotations

import csv
import json
import sys
from math import comb, sqrt
from pathlib import Path

import numpy as np

Z95 = 1.959964


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
	if n == 0:
		return 0.0, 1.0
	p = k / n
	c = (p + z * z / (2 * n)) / (1 + z * z / n)
	h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
	return c - h, c + h


def newcombe_paired(a: int, b: int, c: int, d: int, z: float = Z95) -> tuple[float, float, float]:
	"""a both ok, b A only, c B only, d neither. Returns (diff, lo, hi) of P(A) - P(B)."""
	n = a + b + c + d
	p1, p2 = (a + b) / n, (a + c) / n
	l1, u1 = wilson(a + b, n, z)
	l2, u2 = wilson(a + c, n, z)
	diff = p1 - p2
	den = (a + b) * (c + d) * (a + c) * (b + d)
	phi = 0.0 if den == 0 else (a * d - b * c) / sqrt(den)
	if a * d - b * c > 0:
		phi = max(a * d - b * c - n / 2, 0) / sqrt(den) if den else 0.0
	dl = sqrt(max((p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2, 0))
	du = sqrt(max((u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2, 0))
	return diff, diff - dl, diff + du


def mcnemar(w: int, l: int) -> float:
	n = w + l
	return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(w, l) + 1)) / 2**n)


def compare(rows: list[dict], cond: str, A: str, B: str, rng: np.random.Generator) -> dict:
	R = [
		r
		for r in rows
		if r["condition"] == cond and r.get(f"{A}_ok") not in (None, "") and r.get(f"{B}_ok") not in (None, "")
	]
	ok = lambda r, x: r[f"{x}_ok"] == "1"
	a = sum(ok(r, A) and ok(r, B) for r in R)
	b = sum(ok(r, A) and not ok(r, B) for r in R)
	c = sum(ok(r, B) and not ok(r, A) for r in R)
	d = len(R) - a - b - c
	diff, lo, hi = newcombe_paired(a, b, c, d)
	both = np.array([[float(r[f"{A}_handoff"]), float(r[f"{B}_handoff"])] for r in R if ok(r, A) and ok(r, B)])
	ratio = both[:, 0] / both[:, 1]
	boots = [np.median(ratio[rng.integers(0, len(ratio), len(ratio))]) for _ in range(5000)]
	return {
		"condition": cond,
		"A": A,
		"B": B,
		"n": len(R),
		"A_ok": a + b,
		"B_ok": a + c,
		"A_only": b,
		"B_only": c,
		"mcnemar_p": mcnemar(b, c),
		"diff_pts": round(100 * diff, 2),
		"diff_ci95_pts": [round(100 * lo, 2), round(100 * hi, 2)],
		"time_ratio_median": round(float(np.median(ratio)), 3),
		"time_ratio_ci95": [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)],
		"paired_median_dframes": float(np.median(both[:, 0] - both[:, 1])),
	}


def main() -> int:
	f = Path(sys.argv[1])
	rows = list(csv.DictReader(f.open(encoding="utf-8")))
	rng = np.random.default_rng(20261129)
	plan = [
		("bias", "live", "open"),  # primary
		("shift", "live", "open"),
		("bias", "live", "w2a"),
		("shift", "live", "w2a"),
		("static", "live", "open"),
		("static", "live", "w2a"),
		("shift", "frozen_approach", "live"),
		("bias", "w2a", "open"),
		("shift", "w2a", "open"),
	]
	out = [compare(rows, *p, rng) for p in plan]
	for o in out:
		print(
			f"{o['condition']:6s} {o['A']:15s} vs {o['B']:5s} {o['A_ok']}/{o['B_ok']} +{o['A_only']} -{o['B_only']} p={o['mcnemar_p']:.2g} "
			f"diff {o['diff_pts']:+.1f} [{o['diff_ci95_pts'][0]:+.1f}, {o['diff_ci95_pts'][1]:+.1f}] pts  time x{o['time_ratio_median']} {o['time_ratio_ci95']}"
		)
	(f.parent / "stats.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
