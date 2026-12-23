"""Arm poses of a real simulated calibration session, for the title picture of the perception page (openings.mjs).

python scripts/media/hero3d/calibration_poses.py <folder>   writes poses.json, card.png and an overview sheet
"""

import json
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "bench")]

import bench_physics_expert as bp  # noqa: E402

from digital_twin_armigo.mujoco_cell import handeye as he  # noqa: E402
from digital_twin_armigo.mujoco_cell.handeye_rig import CalibrationCfg, Rig  # noqa: E402

SEED = 7  # the session of stage2_handeye_calib.mp4
GRIPPER = -0.1
ARM = ("base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "camera_mount", "moving_jaw_so101_v1")


def main(out: Path) -> None:
	out.mkdir(parents=True, exist_ok=True)
	cfg = CalibrationCfg(poses=40, spread=2.0, pixel_noise=2.0)
	rig = Rig(bp.sample_layouts(1, SEED, bp.load_top_camera())[0], SEED)
	poses, _ = rig.collect(cfg.poses, np.random.default_rng(SEED + 20_000), cfg.pixel_noise, cfg.spread)
	model, data = rig.cell.model, rig.cell.data
	ids = {name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in ARM}
	table, sheet = [], []
	for n, (q, obj, _, _) in enumerate(poses):
		if len(obj) < 16:  # all four markers
			continue
		rgb = rig.render(q)
		rig.cell.set_joints(np.array([*q, GRIPPER]))  # closed on the handle of the card
		mujoco.mj_forward(model, data)
		bodies = {
			name: [*data.xpos[i].tolist(), *data.xquat[i][[1, 2, 3, 0]].tolist()] for name, i in ids.items() if i >= 0
		}
		card = rig.grip(q) @ rig.grip_from_card
		table.append({"pose": n, "q": q.tolist(), "bodies": bodies, "card": card.tolist()})
		small = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (320, 240), interpolation=cv2.INTER_AREA)
		cv2.putText(small, str(n), (8, 24), 0, 0.8, (0, 0, 255), 2)
		sheet.append(small)
	camera = {"world_from_cam": rig.truth.tolist(), "k": rig.k.tolist()}
	(out / "poses.json").write_text(
		json.dumps({"camera": camera, "card_side": he.card_side_m(), "poses": table}), encoding="utf-8"
	)
	side = round(he.card_side_m() * he.CARD_PX_PER_M)
	card = he.card_board().generateImage(
		(side, side), marginSize=round(he.CARD_MARGIN_M * he.CARD_PX_PER_M), borderBits=1
	)
	cv2.imwrite(str(out / "card.png"), card)
	while len(sheet) % 6:
		sheet.append(np.zeros_like(sheet[0]))
	cv2.imwrite(str(out / "sheet.png"), np.vstack([np.hstack(sheet[i : i + 6]) for i in range(0, len(sheet), 6)]))
	rig.close()
	print(len(table), "poses", ids)


if __name__ == "__main__":
	main(Path(sys.argv[1]))
