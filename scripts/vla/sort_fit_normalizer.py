#!/usr/bin/env python
"""Fit a fresh action/state normalizer on one sort-curriculum training split (lerobot-cuda env).

Writes ``--out`` (never overwrites an existing file) plus a per-joint comparison against ``--reference``
(the frozen normalizer). Statistics follow ``ActionNormalizer.fit``: actions over every recorded episode frame,
states over every training sample; std below eps is replaced by 1.0.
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

from digital_twin_armigo.vla.contract import JOINTS, ActionNormalizer  # noqa: E402
from digital_twin_armigo.vla.sort_dataset import SortCarryDataset  # noqa: E402


def main(argv: list[str] | None = None) -> int:
	p = argparse.ArgumentParser(description=__doc__)
	p.add_argument("--dataset", type=Path, required=True)
	p.add_argument("--reference", type=Path, required=True)
	p.add_argument("--out", type=Path, required=True)
	p.add_argument("--report", type=Path, required=True)
	args = p.parse_args(argv)
	if args.out.exists():
		raise SystemExit(f"refusing to overwrite {args.out}")

	ds = SortCarryDataset(args.dataset)
	actions = np.concatenate([ep["action"] for ep in ds._episodes], axis=0)
	states = np.stack([s.state_vec for s in ds._samples], axis=0)
	new = ActionNormalizer.fit(actions, states)
	new.save(args.out)
	ref = ActionNormalizer.load(args.reference)

	rows = []
	for j, name in enumerate(JOINTS):
		rows.append(
			{
				"joint": name,
				"old_mean": float(ref.action_mean[j]),
				"new_mean": float(new.action_mean[j]),
				"old_std": float(ref.action_std[j]),
				"new_std": float(new.action_std[j]),
				"raw_new_std": float(actions[:, j].std()),
				"old_over_new": float(ref.action_std[j] / new.action_std[j]),
			}
		)
	raw_state_std = states.std(axis=0)
	report = {
		"dataset": str(args.dataset),
		"episodes": len(ds._episodes),
		"samples": len(ds._samples),
		"action_frames": int(len(actions)),
		"reference": str(args.reference),
		"out": str(args.out),
		"action": rows,
		"state_dims_std_replaced_by_1": [int(i) for i in np.where(raw_state_std < new.eps)[0]],
		"state_dims_std_below_0p01": {str(int(i)): float(raw_state_std[i]) for i in np.where((raw_state_std >= new.eps) & (raw_state_std < 0.01))[0]},
		"state_old_std": [float(x) for x in ref.state_std],
		"state_new_std": [float(x) for x in new.state_std],
	}
	args.report.parent.mkdir(parents=True, exist_ok=True)
	args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
	print(json.dumps(rows, indent=2))
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
