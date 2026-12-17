#!/usr/bin/env python
"""Paired dual-success comparison of sort_eval arms (step-distillation gates, docs/vla/SMOLVLA_STEP_DISTILL_PLAN_2026-12-10.md).

Each pair is ``A=B``: two lists of sort_eval output dirs (comma-separated, same order of start suites / noise salts),
paired by (position in the list, layout index). Prints per-part and pooled stats: exact McNemar p, Newcombe paired
95 % CI over layout x part pairs, and a layout-bootstrap 95 % CI of the pooled difference (parts sharing a layout
index, e.g. salts of one suite, are resampled together). Non-inferiority at margin m: both lower bounds > -m.

	python scripts/vla/sort_paired_compare.py \\
		--pair "S5+DSRL=DSRL" "c/S5D_salt0,c/S5D_salt1,c/S5D_salt3=c/DSRL_salt0,c/DSRL_salt1,c/DSRL_salt3" --out compare.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from confirm_stats import mcnemar, newcombe_paired  # noqa: E402


def load_dual(run_dir: Path) -> dict[int, bool]:
	"""Layout index -> dual success (both branches succeed), checked against the run's own summary."""
	d = json.loads((run_dir / "eval_summary.json").read_text(encoding="utf-8"))
	rows = {int(r["index"]): bool(r["green"]["success"] and r["pink"]["success"]) for r in d["layout_rows"]}
	if sum(rows.values()) != d["summary"]["dual_success"]:
		raise ValueError(f"{run_dir}: per-layout dual successes disagree with the summary")
	return rows


def paired_stats(a: np.ndarray, b: np.ndarray) -> dict:
	both, a_only, b_only = int((a & b).sum()), int((a & ~b).sum()), int((~a & b).sum())
	neither = len(a) - both - a_only - b_only
	diff, lo, hi = newcombe_paired(both, a_only, b_only, neither)
	return {
		"n": len(a),
		"A_ok": both + a_only,
		"B_ok": both + b_only,
		"A_only": a_only,
		"B_only": b_only,
		"diff_pp": round(100 * diff, 2),
		"newcombe_ci95_pp": [round(100 * lo, 2), round(100 * hi, 2)],
		"mcnemar_p": round(mcnemar(a_only, b_only), 4),
	}


def compare(a_dirs: list[Path], b_dirs: list[Path], *, margin_pp: float, n_boot: int, seed: int) -> dict:
	if len(a_dirs) != len(b_dirs):
		raise ValueError("A and B need the same number of runs")
	keys: list[tuple[int, int]] = []
	av: list[bool] = []
	bv: list[bool] = []
	parts = []
	for i, (pa, pb) in enumerate(zip(a_dirs, b_dirs)):
		ra, rb = load_dual(pa), load_dual(pb)
		common = sorted(set(ra) & set(rb))
		a = np.array([ra[k] for k in common])
		b = np.array([rb[k] for k in common])
		parts.append({"A": str(pa), "B": str(pb), **paired_stats(a, b)})
		keys += [(i, k) for k in common]
		av += list(a)
		bv += list(b)
	a_all, b_all = np.array(av), np.array(bv)
	pooled = paired_stats(a_all, b_all)
	layouts = sorted({k for _, k in keys})
	pos = {k: j for j, k in enumerate(layouts)}
	sums = np.zeros(len(layouts))
	cnt = np.zeros(len(layouts))
	for (_, k), x, y in zip(keys, a_all, b_all):
		sums[pos[k]] += int(x) - int(y)
		cnt[pos[k]] += 1
	rng = np.random.default_rng(seed)
	idx = rng.integers(0, len(layouts), size=(n_boot, len(layouts)))
	boots = sums[idx].sum(axis=1) / cnt[idx].sum(axis=1)
	pooled["layout_bootstrap_ci95_pp"] = [round(100 * float(np.percentile(boots, q)), 2) for q in (2.5, 97.5)]
	pooled["A_rate_pct"] = round(100 * pooled["A_ok"] / pooled["n"], 2)
	pooled["B_rate_pct"] = round(100 * pooled["B_ok"] / pooled["n"], 2)
	pooled["margin_pp"] = margin_pp
	pooled["noninferior"] = bool(
		pooled["newcombe_ci95_pp"][0] > -margin_pp and pooled["layout_bootstrap_ci95_pp"][0] > -margin_pp
	)
	return {"parts": parts, "pooled": pooled}


def main(argv: list[str] | None = None) -> int:
	p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	p.add_argument("--pair", nargs=2, action="append", metavar=("LABEL", "A_DIRS=B_DIRS"), required=True)
	p.add_argument("--margin-pp", type=float, default=2.0)
	p.add_argument("--n-boot", type=int, default=10000)
	p.add_argument("--seed", type=int, default=0)
	p.add_argument("--out", type=Path, default=None)
	args = p.parse_args(argv)
	result = {}
	for label, spec in args.pair:
		a_spec, b_spec = spec.split("=")
		res = compare(
			[Path(x) for x in a_spec.split(",")],
			[Path(x) for x in b_spec.split(",")],
			margin_pp=args.margin_pp,
			n_boot=args.n_boot,
			seed=args.seed,
		)
		result[label] = res
		print(label, json.dumps(res["pooled"]))
	if args.out is not None:
		args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
