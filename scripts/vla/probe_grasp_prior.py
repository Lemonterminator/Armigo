"""G1 offline probe ① (docs/vla/ACT_GRASP_PLAN_FINAL_2026-11-27.md §6): images fixed, prior shifted, does ACT follow?

For validation ``grasp`` samples, the prior starts at the truth pose and is moved by ``d`` mm in four directions.
Lateral moves turn the base yaw to the brick by ``dtheta = (x*dy - y*dx) / (x^2 + y^2)``; a policy that fully trusts
the prior turns ``shoulder_pan`` by the same angle at the end of its chunk, one that ignores it by zero. Reported per
shift size and segment phase:

- ``follow``: least-squares slope of the chunk-end pan change on ``dtheta`` (sign follows the joint convention;
  |follow| ~ 1 tracks the prior, ~ 0 ignores it);
- ``mean_abs_da_rad``: mean |change| of all joints over the chunk's valid steps;
- the same against ``valid=0`` (prior withheld).

Probe ② (prior fixed, brick moved in the images) needs re-rendering and lands with the G0 perturbation tooling.

	E:/il/lerobot-cuda/Scripts/python.exe scripts/vla/probe_grasp_prior.py \
		--checkpoint C:/scratch/reverse-act/train-02-prior-5k/best --dataset C:/scratch/reverse-act/export/val
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
	sys.path.insert(0, str(ROOT / "src"))

from digital_twin_armigo.vla.dataset import SegmentChunkDataset, vla_collate_fn
from digital_twin_armigo.vla.grasp_prior import PRIOR_FIELD
from digital_twin_armigo.vla.models import ACTWithEndHead

PHASES = {"early": (0, 15), "mid": (30, 60), "late": (60, 10_000)}
DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def main(argv: list[str] | None = None) -> int:
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--checkpoint", type=Path, required=True)
	ap.add_argument("--dataset", type=Path, required=True)
	ap.add_argument("--shifts-mm", type=float, nargs="+", default=[2.0, 5.0, 10.0])
	ap.add_argument("--per-phase", type=int, default=64, help="samples per phase")
	ap.add_argument("--seed", type=int, default=0)
	ap.add_argument("--out", type=Path, default=None, help="JSON report (default: <checkpoint>/probe_prior.json)")
	args = ap.parse_args(argv)

	dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	model = ACTWithEndHead.load_checkpoint(args.checkpoint, device=dev)
	if not model.grasp_prior:
		raise SystemExit(f"{args.checkpoint} has no grasp-prior token")
	ds = SegmentChunkDataset(args.dataset, horizon=model.horizon, augment=False, grasp_prior_noise="none")

	rng = np.random.default_rng(args.seed)
	by_phase: dict[str, list[int]] = {k: [] for k in PHASES}
	for i, s in enumerate(ds._samples):
		if s.segment_kind != "grasp":
			continue
		f = int(ds._episodes[s.ep_pos].segment_frame[s.anchor_row])
		for name, (lo, hi) in PHASES.items():
			if lo <= f < hi:
				by_phase[name].append(i)
	report: dict = {"checkpoint": str(args.checkpoint), "dataset": str(args.dataset), "phases": {}}
	for phase, idxs in by_phase.items():
		pick = rng.choice(idxs, size=min(args.per_phase, len(idxs)), replace=False) if idxs else []
		rows = {d: {"dpan": [], "dtheta": [], "da": []} for d in args.shifts_mm}
		withheld = []
		for i in pick:
			base = vla_collate_fn([ds[int(i)]])
			mask = base["action_mask"][0].bool()
			last = int(mask.nonzero().max())
			a0 = model.predict_chunk(base)[0][0].cpu()
			x, y = (float(v) for v in base[PRIOR_FIELD][0, :2])
			b = dict(base)
			b[PRIOR_FIELD] = torch.zeros_like(base[PRIOR_FIELD])
			withheld.append(float((model.predict_chunk(b)[0][0].cpu() - a0).abs()[mask].mean()))
			for d in args.shifts_mm:
				for ux, uy in DIRS:
					dx, dy = ux * d * 1e-3, uy * d * 1e-3
					b = dict(base)
					p = base[PRIOR_FIELD].clone()
					p[0, 0] += dx
					p[0, 1] += dy
					b[PRIOR_FIELD] = p
					a1 = model.predict_chunk(b)[0][0].cpu()
					rows[d]["dpan"].append(float(a1[last, 0] - a0[last, 0]))
					rows[d]["dtheta"].append((x * dy - y * dx) / (x * x + y * y))
					rows[d]["da"].append(float((a1 - a0).abs()[mask].mean()))
		out = {"samples": len(pick), "withheld_mean_abs_da_rad": float(np.mean(withheld)) if withheld else None}
		for d, r in rows.items():
			dp, dt = np.array(r["dpan"]), np.array(r["dtheta"])
			out[f"{d:g}mm"] = {
				"follow": float(dp @ dt / max(dt @ dt, 1e-12)) if len(dt) else None,
				"mean_abs_dpan_rad": float(np.abs(dp).mean()) if len(dp) else None,
				"mean_abs_dtheta_rad": float(np.abs(dt).mean()) if len(dt) else None,
				"mean_abs_da_rad": float(np.mean(r["da"])) if r["da"] else None,
			}
		report["phases"][phase] = out
		print(phase, json.dumps(out), flush=True)
	path = args.out or (args.checkpoint / "probe_prior.json")
	path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
	print(f"wrote {path}")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
