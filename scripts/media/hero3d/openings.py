"""Turn the pictures of openings.mjs into the title-screen JPEGs.

A trail of earlier poses goes under the arm. In the calibration picture the project's own detector looks for the
markers, and every marker it finds gets a green outline.

python scripts/media/hero3d/openings.py <folder of openings.mjs> showcase/media [name]
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from digital_twin_armigo.mujoco_cell import handeye  # noqa: E402

GREEN = (105, 215, 34)  # BGR, as in stage2_handeye_calib.mp4
source, target = map(Path, sys.argv[1:3])
only = sys.argv[3] if len(sys.argv) > 3 else ""
shots = json.loads(Path(__file__).with_name("openings.json").read_text(encoding="utf-8"))


def read(name: str) -> np.ndarray:
	return cv2.imread(str(source / f"{name}.png")).astype(np.float32)


def outline(picture: np.ndarray) -> np.ndarray:
	image = picture.astype(np.uint8)
	markers = handeye.detect_markers(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
	if sorted(markers) != list(handeye.CARD_IDS):
		raise SystemExit(f"found markers {sorted(markers)}")
	for corners in markers.values():
		points = np.round(corners * 16).astype(np.int32).reshape(-1, 1, 2)
		cv2.polylines(image, [points], True, GREEN, 3, cv2.LINE_AA, shift=4)
	return image


for name, shot in shots.items():
	if only and name != only:
		continue
	for size in ("", "_tall"):
		file = name + size
		picture = read(file)
		if trail := shot.get("trail"):
			bare = read(f"{file}_bare")  # the same view without arm and brick
			layers = [(read(f"{file}_t{i}"), 0.1 + 0.32 * (i / (len(trail) - 1)) ** 1.3) for i in range(len(trail))]
			layers.append((picture, 1.0))
			picture = bare.copy()
			for layer, opacity in layers:
				mask = np.clip((np.abs(layer - bare).max(axis=2) - 6) / 14, 0, 1)
				mask = cv2.GaussianBlur(mask, (0, 0), 0.7)[..., None] * opacity
				picture = picture * (1 - mask) + layer * mask
		if "calibration" in shot:
			picture = outline(picture)
		out = target / f"opening_{file}.jpg"
		cv2.imwrite(str(out), picture.astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 84])
		print(out, out.stat().st_size // 1024, "KB")
