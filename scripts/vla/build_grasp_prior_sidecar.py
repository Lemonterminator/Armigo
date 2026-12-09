"""Write ``meta/grasp_prior.json`` (truth brick pose per episode) for an exported reverse-demo LeRobot dataset.

Reverse demos are planned on ground truth and record no perception, so the sidecar holds the truth pose with
``source: synthetic_truth``; the trainer adds the sampled bias (``vla/grasp_prior.py``). The layout is rebuilt from
the seed (``sample_case``, the same call as ``reverse_grasp_demos.Case``); the resting height comes from placing the
brick once per brick size in a physics cell.

Needs MuJoCo (main repo venv)::

	E:/digital_twin_armigo/.venv/Scripts/python.exe scripts/vla/build_grasp_prior_sidecar.py \
		--dataset C:/scratch/reverse-act/export/train --episodes-dir C:/scratch/reverse-act/gen-train/episodes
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

from digital_twin_armigo.vla.grasp_prior import SIDECAR_NAME, SIDECAR_SCHEMA

V3_OPTS = {"scene": "v3", "split": "train", "cameras": "drift"}


def _rest_z(layout, q: np.ndarray) -> float:
	from digital_twin_armigo.core.constants import SO101_MJCF_DIR
	from digital_twin_armigo.mujoco_cell import Cell
	from digital_twin_armigo.mujoco_cell.episode import PhysicsEpisode
	from digital_twin_armigo.core.physics import load_physics_spec

	cell = Cell(
		layout,
		SO101_MJCF_DIR,
		physics=load_physics_spec(),
		dynamic_clutter=True,
		assisted_grasp=False,
		face_probes=True,
		render_enabled=False,
	)
	PhysicsEpisode(cell, q, layout.brick_xy, layout.brick_yaw_deg, None)
	pos = cell.brick_pos()
	if abs(pos[0] - layout.brick_xy[0]) > 1e-4 or abs(pos[1] - layout.brick_xy[1]) > 1e-4:
		raise RuntimeError(f"placed brick at {pos[:2]} but layout says {layout.brick_xy}")
	return float(pos[2])


def main(argv: list[str] | None = None) -> int:
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--dataset", type=Path, required=True, help="exported LeRobot dataset (has meta/source.json)")
	ap.add_argument(
		"--episodes-dir",
		type=Path,
		nargs="+",
		required=True,
		help="reverse-demo episode roots (ep_<seed>/... or ep_<seed>-<tag>/...); a merged dataset may need several",
	)
	args = ap.parse_args(argv)

	from digital_twin_armigo.agent.twin_mujoco import sample_case

	source = json.loads((args.dataset / "meta" / "source.json").read_text(encoding="utf-8"))
	z_by_size: dict[tuple[float, ...], float] = {}
	rows = []
	for ep in source["episodes"]:
		name = str(ep["source"])
		seed = int(name.removeprefix("ep_").split("-")[0])  # DAgger episodes are ep_<seed>-<tag>
		ep_dir = next((d / name for d in args.episodes_dir if (d / name / "episode.json").exists()), None)
		if ep_dir is None:
			raise FileNotFoundError(f"{name}: not under any --episodes-dir")
		ep_doc = json.loads((ep_dir / "episode.json").read_text(encoding="utf-8"))
		if ep_doc["provenance"].get("source") != "reverse_grasp_demos":
			raise ValueError(f"{name}: not a reverse demo ({ep_doc['provenance'].get('source')!r})")
		layout = sample_case(seed, bool(seed % 2), seed % 6, V3_OPTS)
		size = tuple(float(v) for v in layout.brick_size)
		rg = ep_doc["result"]["reverse_grasp"]
		if any(abs(a - b) > 1e-6 for a, b in zip(size, rg["brick_size"], strict=True)):
			raise ValueError(f"{name}: rebuilt brick size {size} != recorded {rg['brick_size']}")
		if size not in z_by_size:
			q = np.load(ep_dir / "branch-0" / "actions.npz")["state_f64"][0]
			z_by_size[size] = _rest_z(layout, q)
		rows.append(
			{
				"episode_index": int(ep["episode_index"]),
				"source_episode": name,
				"seed": seed,
				"position_m": [round(layout.brick_xy[0], 6), round(layout.brick_xy[1], 6), round(z_by_size[size], 6)],
				"yaw_deg": round(float(layout.brick_yaw_deg), 4),
				"square": bool(size[0] == size[1]),
				"brick_size": list(size),
				"valid": True,
				"source": "synthetic_truth",
				"start": rg.get("start"),
			}
		)
	out = args.dataset / "meta" / SIDECAR_NAME
	out.write_text(
		json.dumps(
			{
				"schema": SIDECAR_SCHEMA,
				"frame": "robot base (= sim world), brick centre, metres; yaw in degrees",
				"note": "truth pose; the trainer adds a sampled bias (vla/grasp_prior.py). Not a model input as is.",
				"rest_z_by_size": {"x".join(f"{v:g}" for v in k): v for k, v in z_by_size.items()},
				"episodes": rows,
			},
			indent=1,
		)
		+ "\n",
		encoding="utf-8",
	)
	print(f"wrote {out}: {len(rows)} episodes, {len(z_by_size)} brick sizes {z_by_size}")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
