"""Batched video writes for LeRobot dataset export (far fewer SSD writes).

LeRobot 0.6 writes an exported episode's videos in two wasteful steps:

- every camera frame goes to disk as a PNG first, and the episode's MP4 is encoded from those PNGs;
- each episode's MP4 is appended to the current video file by re-muxing the whole file
  (``concatenate_video_files([latest, episode], latest)``), so a file that ends up with N episodes is rewritten N
  times: O(N^2) bytes.

Measured on a DAgger export (8 shards of ~100 episodes): ~22 GB written per shard for ~0.35 GB of output.

:func:`create_dataset` fixes both: ``streaming_encoding=True`` feeds frames from memory to LeRobot's own encoder
threads (no PNGs), and :func:`install` keeps each episode's MP4 (encoded once, small) until its target file is full
or the dataset is finalised, then writes that file with a single concatenation. The output layout, codec settings and
metadata are LeRobot's.
"""

from __future__ import annotations

import shutil
import types
from pathlib import Path
from typing import Any


def install(writer: Any) -> None:
	"""Replace ``writer._save_episode_video`` (per-episode append) with deferred, one-shot concatenation per file.

	Only for a freshly created dataset: on a resumed one (the first saved episode is not episode 0) it keeps
	LeRobot's own behaviour."""
	from lerobot.datasets.io_utils import get_file_size_in_mb, write_info
	from lerobot.datasets.utils import update_chunk_file_indices
	from lerobot.datasets.video_utils import concatenate_video_files, get_video_duration_in_s

	original = writer._save_episode_video
	original_flush = writer.flush_pending_videos
	# video_key -> {"chunk", "file", "path": target MP4 (holds the file's first episode), "parts": later episodes'
	# MP4s, "size_mb", "duration_s"}
	files: dict[str, dict[str, Any]] = {}
	resumed: set[str] = set()

	def write_file(video_key: str) -> None:
		st = files.pop(video_key, None)
		if st is None or not st["parts"]:
			return
		concatenate_video_files([st["path"], *st["parts"]], st["path"])
		for part in st["parts"]:
			shutil.rmtree(part.parent, ignore_errors=True)

	def save_episode_video(self, video_key: str, episode_index: int, temp_path: Path | None = None) -> dict:
		if video_key in resumed or (video_key not in files and episode_index != 0):
			resumed.add(video_key)
			return original(video_key, episode_index, temp_path=temp_path)
		ep_path = (
			Path(temp_path) if temp_path is not None else self._encode_temporary_episode_video(video_key, episode_index)
		)
		ep_size_mb = get_file_size_in_mb(ep_path)
		ep_duration_s = get_video_duration_in_s(ep_path)

		st = files.get(video_key)
		if st is not None and st["size_mb"] + ep_size_mb >= self._meta.video_files_size_in_mb:
			chunk, file = update_chunk_file_indices(st["chunk"], st["file"], self._meta.chunks_size)
			write_file(video_key)
			st = None
		elif st is None:
			chunk, file = 0, 0
		if st is None:  # the episode opens a new file: it becomes the file as is
			path = self._root / self._meta.video_path.format(video_key=video_key, chunk_index=chunk, file_index=file)
			path.parent.mkdir(parents=True, exist_ok=True)
			shutil.move(str(ep_path), str(path))
			shutil.rmtree(str(ep_path.parent), ignore_errors=True)
			st = files[video_key] = {"chunk": chunk, "file": file, "path": path, "parts": [], "size_mb": ep_size_mb}
			from_s = 0.0
		else:  # appended when the file is written
			from_s = st["duration_s"]
			st["parts"].append(ep_path)
			st["size_mb"] += ep_size_mb
		st["duration_s"] = from_s + ep_duration_s

		if episode_index == 0:  # as LeRobot: video info is probed from chunk 0 / file 0, which holds episode 0
			self._meta.update_video_info(
				video_key,
				video_encoder=self._depth_encoder if video_key in self._meta.depth_keys else self._rgb_encoder,
			)
			write_info(self._meta.info, self._meta.root)
		return {
			"episode_index": episode_index,
			f"videos/{video_key}/chunk_index": st["chunk"],
			f"videos/{video_key}/file_index": st["file"],
			f"videos/{video_key}/from_timestamp": from_s,
			f"videos/{video_key}/to_timestamp": from_s + ep_duration_s,
		}

	def flush_pending_videos(self) -> None:
		original_flush()
		for video_key in list(files):
			write_file(video_key)

	writer._save_episode_video = types.MethodType(save_episode_video, writer)
	writer.flush_pending_videos = types.MethodType(flush_pending_videos, writer)


def create_dataset(**kwargs: Any) -> Any:
	"""``LeRobotDataset.create`` with streaming encoding (no per-frame PNGs) and batched video writes."""
	from lerobot.datasets.lerobot_dataset import LeRobotDataset

	dataset = LeRobotDataset.create(streaming_encoding=True, **kwargs)
	if dataset.writer is not None:
		install(dataset.writer)
	return dataset
