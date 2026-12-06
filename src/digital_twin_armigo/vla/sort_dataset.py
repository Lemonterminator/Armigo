"""PyTorch Dataset for Round-1 SmolVLA instruction-sorting carry-and-hold demonstrations.

Loads lossless FFV1 MKV + arrays episodes written by ``sort_carry.write_sort_episode`` under the frozen v3
input contract (``state[31:34] == 0``), with explicit masking across the handoff boundary and end-step targets
aligned to the first steady READY frame.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .contract import ACTION_DIM, STATE_DIM, STUDENT_CAMERAS, STUDENT_CAMERA_NAMES
from .dataset import _decode_frame_pyav_cached, vla_collate_fn
from .sort_carry import SORT_HORIZON, SORT_INSTRUCTION_TEMPLATE, encode_sort_state

try:
	import torch
	import torch.nn.functional as F
	from torch.utils.data import Dataset as _BaseDataset
except ImportError:  # pragma: no cover
	torch = None
	F = None
	_BaseDataset = object


@dataclass(frozen=True)
class _SortSampleSpec:
	ep_idx: int
	frame_idx: int
	state_vec: np.ndarray  # (38,) float32
	action_chunk: np.ndarray  # (H, 6) float32
	action_mask: np.ndarray  # (H,) bool
	end_step_target: int
	task: str
	plate: str
	segment_frame: int
	n_carry_frames: int
	ready_frame: int


class SortCarryDataset(_BaseDataset):
	"""Dataset of positive carry-and-hold episodes with exact v3 state encoding and boundary masking."""

	def __init__(
		self,
		root: str | Path,
		*,
		horizon: int = SORT_HORIZON,
		uint8_images: bool = True,
		episode_dirs: Sequence[Path] | None = None,
		skip_first_frames: int = 0,
	) -> None:
		"""``skip_first_frames`` drops the first N samples of every episode (their frames still feed the action chunks
		of later samples). Used for DAgger corrections, whose first frames are the teacher's min-jerk start from rest:
		a hard brake from the student's moving state that the demos never show."""
		if torch is None:
			raise RuntimeError("PyTorch is required for SortCarryDataset")
		self.root = Path(root)
		self.horizon = int(horizon)
		self.uint8_images = bool(uint8_images)

		if episode_dirs is not None:
			ep_paths = [Path(p) for p in episode_dirs]
		else:
			ep_paths = sorted(p for p in self.root.iterdir() if p.is_dir() and (p / "meta.json").is_file())
		if not ep_paths:
			raise ValueError(f"no episodes found under {self.root}")

		self._episodes: list[dict[str, Any]] = []
		self._samples: list[_SortSampleSpec] = []

		for ep_idx, ep_dir in enumerate(ep_paths):
			meta = json.loads((ep_dir / "meta.json").read_text(encoding="utf-8"))
			plate = str(meta["target_plate"])
			task_str = str(meta.get("instruction") or SORT_INSTRUCTION_TEMPLATE.format(plate=plate))
			with np.load(ep_dir / "arrays.npz", allow_pickle=False) as z:
				q_t = np.asarray(z["q_t"], dtype=np.float32)
				q_prev = np.asarray(z["q_prev"], dtype=np.float32)
				prev_action = np.asarray(z["prev_action"], dtype=np.float32)
				gripper_cmd = np.asarray(z["gripper_cmd"], dtype=np.float32).reshape(-1)
				action = np.asarray(z["action"], dtype=np.float32)
				seg_frame = np.asarray(z["segment_frame"], dtype=np.int64).reshape(-1)

			n = len(action)
			if n < 1:
				raise ValueError(f"{ep_dir} has 0 frames")
			ready_frame = int(meta.get("ready_frame", n))
			if ready_frame < 1 or ready_frame > n:
				raise ValueError(f"{ep_dir}: invalid ready_frame={ready_frame} for n={n}")
			last_valid_act = action[ready_frame - 1]
			video_paths = {
				cam_key: str(ep_dir / f"{cam_name}.mkv")
				for cam_name, cam_key in zip(STUDENT_CAMERA_NAMES, STUDENT_CAMERAS, strict=True)
			}
			self._episodes.append(
				{
					"dir": str(ep_dir),
					"meta": meta,
					"plate": plate,
					"task": task_str,
					"n_frames": n,
					"ready_frame": ready_frame,
					"video_paths": video_paths,
					"action": action,
				}
			)

			for t in range(min(int(skip_first_frames), max(0, n - 1)), n):
				cvl = ready_frame - t  # remaining carry frames to first steady READY frame (0 on terminal READY frame)
				if cvl <= 0:
					action_mask = np.zeros(self.horizon, dtype=bool)
					action_chunk = np.repeat(last_valid_act[None, :], self.horizon, axis=0).astype(np.float32)
					end_target = 0
				else:
					valid_h = min(self.horizon, cvl)
					action_mask = np.zeros(self.horizon, dtype=bool)
					action_mask[:valid_h] = True
					action_chunk = np.empty((self.horizon, ACTION_DIM), dtype=np.float32)
					action_chunk[:valid_h] = action[t : t + valid_h]
					if valid_h < self.horizon:
						# Masked steps past handoff repeat the last valid carry-hold action
						action_chunk[valid_h:] = last_valid_act
					end_target = cvl if cvl <= self.horizon else (self.horizon + 1)

				state_vec = encode_sort_state(
					q_t=q_t[t],
					q_prev=q_prev[t],
					prev_action=prev_action[t],
					gripper_cmd=float(gripper_cmd[t]),
					plate=plate,
					segment_frame=int(seg_frame[t]),
				)
				self._samples.append(
					_SortSampleSpec(
						ep_idx=ep_idx,
						frame_idx=t,
						state_vec=state_vec,
						action_chunk=action_chunk,
						action_mask=action_mask,
						end_step_target=int(end_target),
						task=task_str,
						plate=plate,
						segment_frame=int(seg_frame[t]),
						n_carry_frames=n,
						ready_frame=ready_frame,
					)
				)

	def __len__(self) -> int:
		return len(self._samples)

	def __getitem__(self, idx: int) -> dict[str, Any]:
		spec = self._samples[idx]
		ep = self._episodes[spec.ep_idx]
		ts = float(spec.frame_idx) / 30.0
		images: dict[str, Any] = {}
		for cam_key, vpath in ep["video_paths"].items():
			images[cam_key] = _decode_frame_pyav_cached(vpath, ts, 0.005, uint8=self.uint8_images)
		return {
			**images,
			"observation.state": torch.from_numpy(spec.state_vec.copy()),
			"action": torch.from_numpy(spec.action_chunk.copy()),
			"action_mask": torch.from_numpy(spec.action_mask.copy()),
			"end_step_target": torch.tensor(spec.end_step_target, dtype=torch.int64),
			"sample_weight": torch.tensor(1.0, dtype=torch.float32),
			"segment_frame": torch.tensor(spec.segment_frame, dtype=torch.int64),
			"task": spec.task,
			"segment_kind": "carry_to_bowl",
			"is_synthesized_zero_frame": False,
		}

	def end_step_class_weights(self, *, max_weight: float = 3.0, mode: str = "group_balanced") -> np.ndarray:
		num_classes = self.horizon + 2
		counts = np.zeros(num_classes, dtype=np.float64)
		for s in self._samples:
			if 0 <= s.end_step_target < num_classes:
				counts[s.end_step_target] += 1.0
		total = float(counts.sum())
		if total <= 0.0:
			return np.ones(num_classes, dtype=np.float32)
		weights = np.ones(num_classes, dtype=np.float64)
		if mode == "group_balanced":
			c_in = float(counts[: self.horizon + 1].sum())
			c_out = float(counts[self.horizon + 1])
			if c_in > 0.0 and c_out > 0.0:
				w_in = float(np.clip(c_out / c_in, 1.0, float(max_weight)))
				weights[: self.horizon + 1] = w_in
				weights[self.horizon + 1] = 1.0
		elif mode == "inverse_freq":
			max_c = float(counts.max())
			present = counts > 0
			weights[present] = np.clip(max_c / counts[present], 1.0, float(max_weight))
		else:
			raise ValueError(f"unknown class weight mode {mode!r}; expected 'group_balanced' or 'inverse_freq'")
		mean_sw = float((weights * counts).sum() / total)
		if mean_sw > 0.0:
			weights = weights / mean_sw
		return weights.astype(np.float32)

	def empirical_stats(self) -> dict[str, Any]:
		actions = np.concatenate([ep["action"] for ep in self._episodes], axis=0).astype(np.float64)
		states = np.stack([s.state_vec for s in self._samples], axis=0).astype(np.float64)
		return {
			"episodes": len(self._episodes),
			"samples": len(self._samples),
			"action_mean": actions.mean(axis=0).tolist(),
			"action_std": actions.std(axis=0).tolist(),
			"action_min": actions.min(axis=0).tolist(),
			"action_max": actions.max(axis=0).tolist(),
			"state_mean": states.mean(axis=0).tolist(),
			"state_std": states.std(axis=0).tolist(),
		}

	def verify_masks(self) -> dict[str, Any]:
		"""Verify boundary action masks, end_step_target alignment, v3 state zeroing, and gripper hold."""
		oob_checked = 0
		in_horizon_checked = 0
		zero_frame_checked = 0
		max_gripper_action = -1e9
		max_bowl_slot_abs = 0.0
		for s in self._samples:
			cvl = s.ready_frame - s.frame_idx
			if cvl <= 0:
				zero_frame_checked += 1
				assert not bool(np.any(s.action_mask)), "expected all-False action_mask on terminal READY frame"
				assert s.end_step_target == 0, f"expected end_step_target==0 on terminal frame, got {s.end_step_target}"
			elif cvl <= self.horizon:
				oob_checked += 1
				assert bool(np.all(s.action_mask[:cvl])), f"expected True mask[:{cvl}]"
				if cvl < self.horizon:
					assert not bool(np.any(s.action_mask[cvl:])), f"unmasked OOB action past {cvl}"
				assert s.end_step_target == cvl, f"end_step_target {s.end_step_target} != {cvl}"
			else:
				in_horizon_checked += 1
				assert bool(np.all(s.action_mask)), "expected full True mask when cvl > H"
				assert s.end_step_target == self.horizon + 1
			valid_acts = s.action_chunk[s.action_mask]
			if len(valid_acts):
				max_gripper_action = max(max_gripper_action, float(np.max(valid_acts[:, 5])))
			max_bowl_slot_abs = max(max_bowl_slot_abs, float(np.max(np.abs(s.state_vec[31:34]))))
		return {
			"total_samples": len(self._samples),
			"zero_frame_samples": zero_frame_checked,
			"oob_horizon_samples": oob_checked,
			"in_horizon_samples": in_horizon_checked,
			"max_supervised_gripper_action_rad": round(max_gripper_action, 6),
			"max_state_bowl_onehot_abs": max_bowl_slot_abs,
			"pass": max_bowl_slot_abs == 0.0 and max_gripper_action <= 0.20,
		}


def compute_ordinal_end_step_loss(
	logits: Any,
	targets: Any,
	class_weights: Any | None = None,
	*,
	horizon: int = SORT_HORIZON,
	sigma: float = 1.5,
) -> Any:
	"""Weighted cross-entropy with truncated-Gaussian ordinal smoothing over ``0..H`` (never into ``H+1``)."""
	logits_f = logits.float()
	num_classes = int(horizon) + 2
	if logits_f.shape[-1] != num_classes:
		raise ValueError(f"expected logits shape (..., {num_classes}), got {tuple(logits_f.shape)}")

	tgt = targets.to(device=logits_f.device, dtype=torch.long)
	if sigma <= 0.0:
		cw = class_weights.to(device=logits_f.device, dtype=torch.float32) if class_weights is not None else None
		return F.cross_entropy(logits_f, tgt, weight=cw, reduction="none").mean()

	# Build soft target distribution: sharp one-hot for class H+1, truncated Gaussian on 0..H otherwise
	soft = torch.zeros_like(logits_f)
	is_out = tgt == (horizon + 1)
	if is_out.any():
		soft[is_out, horizon + 1] = 1.0
	if (~is_out).any():
		idx_in = ~is_out
		cls_vals = torch.arange(horizon + 1, device=logits_f.device, dtype=torch.float32).unsqueeze(0)
		diff = cls_vals - tgt[idx_in].float().unsqueeze(1)
		g = torch.exp(-0.5 * (diff / float(sigma)) ** 2)
		g = g / g.sum(dim=1, keepdim=True).clamp_min(1e-12)
		soft[idx_in, : horizon + 1] = g

	log_probs = F.log_softmax(logits_f, dim=-1)
	per_sample = -(soft * log_probs).sum(dim=-1)
	if class_weights is not None:
		cw = class_weights.to(device=logits_f.device, dtype=torch.float32)
		per_sample = per_sample * cw[tgt]
	return per_sample.mean()


def compute_end_head_diagnostics(logits: Any, targets: Any, *, horizon: int = SORT_HORIZON) -> dict[str, float | None]:
	"""Return unweighted CE and human-interpretable end-head metrics without mutating gradients."""
	with torch.no_grad():
		logits_f = logits.float()
		tgt = targets.to(device=logits_f.device, dtype=torch.long)
		unw_ce = float(F.cross_entropy(logits_f, tgt).item())
		preds = logits_f.argmax(dim=-1)
		m_out = tgt == (horizon + 1)
		m_in = tgt <= horizon
		acc_out = float((preds[m_out] == (horizon + 1)).float().mean().item()) if m_out.any() else None
		false_early = float((preds[m_out] <= horizon).float().mean().item()) if m_out.any() else None
		in_recall = float((preds[m_in] <= horizon).float().mean().item()) if m_in.any() else None
		mae_in = float((preds[m_in] - tgt[m_in]).abs().float().mean().item()) if m_in.any() else None
		return {
			"l_done_unw": unw_ce,
			"end_acc_51": acc_out,
			"end_false_early": false_early,
			"end_in_recall": in_recall,
			"end_mae_in": mae_in,
		}


def sort_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
	out = vla_collate_fn(batch)
	out["segment_frame"] = torch.stack([item["segment_frame"] for item in batch], dim=0)
	return out
