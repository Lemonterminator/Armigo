#!/usr/bin/env python
"""Collect a new stratified set of held-brick starts (no teacher demos) for the sort curriculum.

Used for dev128b (2026-12-02) and the DAgger round training starts. The new set is balanced 16 per 2x2x2 stratum
(defect/good x green left/right x near plate green/pink) and is checked for zero overlap with every existing
curriculum split (``--forbid-summary``), the eval_seeds.py registry and committed config suites.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
	sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts/vla") not in sys.path:
	sys.path.insert(0, str(ROOT / "scripts/vla"))

from digital_twin_armigo.vla.sort_carry import DEFAULT_DETECTOR, DEFAULT_SCRATCH_ROOT, assert_seeds_disjoint  # noqa: E402
from sort_calib_handoff import collect_stratified_starts  # noqa: E402


def load_seeds(summary: Path) -> list[int]:
	return [int(s) for s in json.loads(summary.read_text(encoding="utf-8"))["accepted_seeds"]]


def main(argv: list[str] | None = None) -> int:
	p = argparse.ArgumentParser(description=__doc__)
	p.add_argument("--split-name", required=True)
	p.add_argument("--start-seed", type=int, required=True)
	p.add_argument("--range-stop", type=int, required=True, help="exclusive end of the seed block this split may use")
	p.add_argument("--per-stratum", type=int, default=16)
	p.add_argument("--workers", type=int, default=6)
	p.add_argument("--scratch-root", type=Path, default=DEFAULT_SCRATCH_ROOT)
	p.add_argument("--detector", type=Path, default=DEFAULT_DETECTOR)
	p.add_argument("--forbid-summary", type=Path, action="append", default=[])
	p.add_argument("--max-plate-spacing-m", type=float, default=None)
	args = p.parse_args(argv)

	forbid: list[int] = []
	forbid_sources: dict[str, dict[str, int]] = {}
	for s in args.forbid_summary:
		seeds = load_seeds(s)
		forbid.extend(seeds)
		forbid_sources[str(s)] = {"n": len(seeds), "min": min(seeds), "max": max(seeds)}

	starts_root = args.scratch_root / f"starts/{args.split_name}"
	_, summary = collect_stratified_starts(
		split_name=args.split_name,
		start_seed=args.start_seed,
		per_stratum=args.per_stratum,
		starts_root=starts_root,
		detector=args.detector,
		workers=args.workers,
		also_forbid=forbid,
		max_plate_spacing_m=args.max_plate_spacing_m,
	)
	seeds = [int(s) for s in summary["accepted_seeds"]]
	assert_seeds_disjoint(seeds, also_forbid=forbid)
	out_of_block = [s for s in seeds if not (args.start_seed <= s < args.range_stop)]
	if out_of_block:
		raise SystemExit(f"seeds outside the allotted block: {out_of_block[:5]}")
	check = {
		"split": args.split_name,
		"block": [args.start_seed, args.range_stop],
		"n": len(seeds),
		"max_plate_spacing_m": args.max_plate_spacing_m,
		"seed_min": min(seeds),
		"seed_max": max(seeds),
		"duplicates": len(seeds) - len(set(seeds)),
		"overlap_with_forbid_sets": len(set(seeds) & set(forbid)),
		"forbid_sources": forbid_sources,
		"assert_seeds_disjoint": "pass (eval_seeds registry incl. FINAL_TEST, RL_PPO_DEV, PPO sealed; legacy 0-999999; v3 3M; config/vla + config/agent_bench)",
	}
	(starts_root / "overlap_check.json").write_text(json.dumps(check, indent=2) + "\n", encoding="utf-8")
	print(json.dumps({**{k: v for k, v in summary.items() if k not in ("accepted_seeds", "accepted_dirs")}, "overlap": check}, indent=2))
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
