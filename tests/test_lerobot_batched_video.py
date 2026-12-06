"""Batched LeRobot video writes (src/digital_twin_armigo/lerobot_batched_video.py) give LeRobot's own dataset."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("lerobot")
pytest.importorskip("av")

FEATURES = {
	"observation.images.cam": {"dtype": "video", "shape": (192, 192, 3), "names": ["height", "width", "channels"]},
	"observation.state": {"dtype": "float32", "shape": (2,), "names": ["a", "b"]},
}


def _frames(ep: int, n: int) -> list[np.ndarray]:
	"""Noise stays large in AV1 (~0.3-0.6 MB an episode), so 1 MB video files roll over."""
	rng = np.random.default_rng(ep)
	return [rng.integers(0, 256, (192, 192, 3), dtype=np.uint8) for _ in range(n)]


def _write(root, batched: bool, lengths: list[int]):
	from lerobot.datasets.lerobot_dataset import LeRobotDataset

	from digital_twin_armigo.lerobot_batched_video import create_dataset

	kw = {"repo_id": "local/t", "fps": 30, "root": root, "use_videos": True, "features": FEATURES}
	kw["video_files_size_in_mb"] = 1
	ds = create_dataset(**kw) if batched else LeRobotDataset.create(**kw)
	for ep, n in enumerate(lengths):
		for i, img in enumerate(_frames(ep, n)):
			ds.add_frame(
				{"observation.images.cam": img, "observation.state": np.array([ep, i], np.float32), "task": "t"}
			)
		ds.save_episode(parallel_encoding=False)
	ds.finalize()
	return root


def test_batched_writes_match_lerobot_across_file_rollover(tmp_path):
	import pandas as pd
	from lerobot.datasets.lerobot_dataset import LeRobotDataset

	lengths = [30, 45, 30, 60, 30, 30, 45]
	old = LeRobotDataset("local/t", root=_write(tmp_path / "old", False, lengths), video_backend="pyav")
	new = LeRobotDataset("local/t", root=_write(tmp_path / "new", True, lengths), video_backend="pyav")

	def episodes(root):
		return pd.concat(pd.read_parquet(f) for f in sorted((root / "meta" / "episodes").rglob("*.parquet")))

	eo, en = episodes(tmp_path / "old"), episodes(tmp_path / "new")
	cols = [c for c in eo.columns if c.startswith("videos/")]
	assert eo["videos/observation.images.cam/file_index"].nunique() > 1  # the 1 MB limit rolled over to new files
	for c in cols:
		assert np.allclose(eo[c].to_numpy(float), en[c].to_numpy(float)), c
	assert not list((tmp_path / "new").rglob("*.png"))  # streaming: no per-frame PNGs
	assert sorted(p.name for p in (tmp_path / "new" / "videos").rglob("*.mp4")) == sorted(
		p.name for p in (tmp_path / "old" / "videos").rglob("*.mp4")
	)
	for i in (0, 29, 30, 74, 75, 164, old.num_frames - 1):
		a, b = old[i], new[i]
		assert np.array_equal(a["observation.images.cam"].numpy(), b["observation.images.cam"].numpy()), i
		assert np.array_equal(a["observation.state"].numpy(), b["observation.state"].numpy()), i
