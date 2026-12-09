"""M3 trial observer for deterministic, checked A/B replay at the first lift boundary."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, is_dataclass
from pathlib import Path

import mujoco
import numpy as np
from final_m3 import _trial

from digital_twin_armigo.agent.lift_reshape import LIFT_FRAMES, command_peak, reshape_lift
from digital_twin_armigo.agent.twin_mujoco import STATE_SPEC, brick_to_json
from digital_twin_armigo.core.constants import FPS
from digital_twin_armigo.mujoco_cell.grasp_geometry import Kinematics, quat_xyzw_to_mat

COLLISION_LIMITS_N = {"robot": 3.0, "jaw_environment": 2.0}
HEIGHT_BANDS_MM = (5, 10, 20, 30)


class PairMismatch(Exception):
	"""Invalid experiment pair. This must not be interpreted as a policy fault by the controller."""


def _encode(value):
	if isinstance(value, np.ndarray):
		arr = np.ascontiguousarray(value)
		return {"shape": arr.shape, "dtype": arr.dtype.str, "bytes_sha256": hashlib.sha256(arr).hexdigest()}
	if isinstance(value, np.generic):
		return value.item()
	if is_dataclass(value):
		return asdict(value)
	raise TypeError(f"cannot hash {type(value).__name__}")


def digest(value) -> str:
	encoded = json.dumps(value, default=_encode, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
	return hashlib.sha256(encoded).hexdigest()


def _collision_channels(contacts) -> list[str]:
	values = np.asarray(contacts, dtype=np.float64).reshape(-1, 2)
	return [name for i, (name, limit) in enumerate(COLLISION_LIMITS_N.items()) if np.any(values[:, i] > limit)]


def _height_crossings(data: dict, lift_frames: int) -> dict:
	z = data["tcp_pos"][:, 2]
	rel = data["gripper_relative_brick"]
	forces = data["pinch_normal"]
	samples = {}
	for height in HEIGHT_BANDS_MM:
		crossed = np.flatnonzero(z[2 : 2 + lift_frames] - z[1] >= height / 1000)
		if not len(crossed):
			continue
		i = int(crossed[0]) + 2
		samples[str(height)] = {
			"lift_frame": i - 2,
			"min_pinch_n": float(forces[i].min()),
			"slip_mm": float(np.linalg.norm(rel[i] - rel[1]) * 1000),
		}
	return samples


def _boundary(twin) -> dict:
	cell, ep, ex = twin.cell, twin.ep, twin.expert
	state = np.empty(mujoco.mj_stateSize(cell.model, STATE_SPEC))
	mujoco.mj_getState(cell.model, cell.data, state, STATE_SPEC)
	f = ep.filt
	filters = None if f is None else [f.cfg, list(f._queue), f._prev_out, f._backlash_pos]
	rng = {
		name: v.bit_generator.state
		for obj in (twin, cell)
		for name, v in vars(obj).items()
		if isinstance(v, np.random.Generator)
	}
	perturbation = [dict(e) for e in twin.record.events if e["kind"] == "perturbation"]
	for event in perturbation:
		event.pop("wall_time_s", None)
	components = {
		"integration": state,
		"filter": filters,
		"contact": [twin._contact.prev, ex._no_dual, ex.lost, ex.aborted, twin._clamped, twin._blocked],
		"expert": [ex.last, ex._frame_idx, ex.p, ex.rp],
		"belief": [
			twin._grip_from_brick,
			brick_to_json(twin.brick_est),
			twin._cam_est,
			twin._cam_k,
			twin._baseline_depth,
			twin.bowls,
		],
		"clock": vars(twin.clock),
		"history": {key: np.asarray(values) for key, values in ep._logs.items()},
		"segments": [twin._checkpoint_extra(), ep.n_frames, twin.total_frames],
		"previous_targets": twin.targets[-2:],
		"perturbation": perturbation,
		"rng": rng,
	}
	return {name: digest(value) for name, value in components.items()}


class LiftObserver:
	def __init__(self, *, cap: float | None = None, expected: dict | None = None) -> None:
		self.cap = cap
		self.expected = expected
		self.boundary_frame = None
		self.report: dict = {}
		self.policy = self.remote = self.original_run = self.kin = None
		self._in_lift = False

	def attach(self, twin, policy) -> None:
		self.policy, self.remote = policy, policy.predictor
		self.original_run = twin.run_segment
		policy.predictor = self

		def run_segment(seg):
			prev = twin.segments[-1] if twin.segments else {}
			if (
				self.boundary_frame is not None
				or seg.kind != "lift"
				or twin.clock is None
				or not twin._clamped
				or prev.get("kind") != "grasp"
				or prev.get("reason") != "event_cut"
			):
				return self.original_run(seg)
			self.boundary_frame = twin.ep.n_frames
			self.boundary_parts = _boundary(twin)
			self.boundary_hash = digest(self.boundary_parts)
			if self.cap is not None:
				if self.expected is None:
					raise PairMismatch("B reached first lift before A")
				if self.boundary_hash != self.expected["boundary_sha256"]:
					diff = sorted(
						k for k, v in self.boundary_parts.items() if v != self.expected["boundary_parts"].get(k)
					)
					raise PairMismatch(f"lift state differs before intervention: {diff}")
			self.kin = Kinematics(twin.cell)
			self.previous = np.asarray(twin.targets[-2:], dtype=np.float64)
			self.lo, self.hi = twin.expert._lo, twin.expert._hi
			self._in_lift = True
			try:
				return self.original_run(seg)
			finally:
				self._in_lift = False

		twin.run_segment = run_segment

	def predict(self, payload):
		if not self._in_lift or self.report or payload["task"].get("kind") != "lift" or payload["segment_frame"] != 0:
			return self.remote.predict(payload)
		request_hash = digest(payload)
		if self.cap is None:
			response = self.remote.predict(payload)
		else:
			if request_hash != self.expected["request_sha256"]:
				raise PairMismatch("first lift request differs before intervention")
			response = self.expected["first_reply"]
		semantic = {k: response[k] for k in ("actions", "end_step_probs", "predicted_end_step")}
		lo, hi = self.lo, self.hi
		available = np.asarray(semantic["actions"], dtype=np.float64)
		horizon = len(available)
		end_step = semantic["predicted_end_step"]
		usable = min(horizon, 50, end_step if 0 <= end_step <= horizon else horizon)
		commands = np.clip(available[:usable], lo, hi)
		native_peak = command_peak(self.kin, self.previous, commands) if usable >= LIFT_FRAMES else None
		self.report = {
			"boundary_frame": self.boundary_frame,
			"boundary_sha256": self.boundary_hash,
			"boundary_parts": self.boundary_parts,
			"request_sha256": request_hash,
			"first_reply_sha256": digest(semantic),
			"first_reply": semantic,
			"command_peak": native_peak,
			"command_peak_sent": native_peak,
			"status": "native" if self.cap is None else "short_chunk",
		}
		if self.cap is None:
			return response
		if self.report["first_reply_sha256"] != self.expected["first_reply_sha256"]:
			raise PairMismatch("archived first reply differs from A digest")
		if usable >= LIFT_FRAMES:
			reshaped, status = reshape_lift(self.kin, self.previous, commands, self.cap)
			self.report["status"] = status
			if status == "applied":
				applied = available.copy()
				applied[:LIFT_FRAMES] = reshaped[:LIFT_FRAMES]
				self.report["command_peak_sent"] = command_peak(self.kin, self.previous, reshaped)
				semantic = {**semantic, "actions": applied.tolist()}
		return {**semantic, "latency_ms": 0.0}

	def finish(self, twin, clock, first, out: Path) -> dict:
		start = first["grasp_start"] if first["grasp_start"] is not None else first["attempt_start_frame"]
		stop = first["end_frame"]
		first_collision = _collision_channels(twin.record.contacts[start:stop])
		if not self.report:
			if self.boundary_frame is not None or self.expected:
				raise PairMismatch("a lift boundary had no matching first ACT response")
			return {"lift_collision": False, "first_collision_channels": first_collision, "lift_pair": None}
		frame = self.boundary_frame
		pre = frame - 2
		lift_commands = np.asarray([target for i, target, _, seg in clock.cmds if seg == "lift" and frame <= i < stop])
		lift_n = len(lift_commands)
		if lift_n and not np.isfinite(lift_commands).all():
			raise PairMismatch("nonfinite command in executed lift")
		tel = twin.ep._logs
		fields = ("tcp_pos", "ee_quat", "brick_pos", "qpos", "q_cmd", "pinch_normal")
		data = {name: np.asarray(tel[name][pre:stop]) for name in fields}
		data["contact_peaks"] = np.asarray(twin.record.contacts[pre:stop])
		data["prefilter_lift_target"] = lift_commands
		data["frame"] = np.arange(pre, stop)
		z = data["tcp_pos"][:, 2]
		data["vertical_velocity"] = np.r_[np.nan, np.diff(z) * FPS]
		data["vertical_acceleration"] = np.r_[np.nan, np.nan, np.diff(z, n=2) * FPS**2]
		data["gripper_relative_brick"] = np.stack(
			[
				quat_xyzw_to_mat(q).T @ (p - tcp)
				for q, p, tcp in zip(data["ee_quat"], data["brick_pos"], data["tcp_pos"], strict=True)
			]
		)
		lost = np.flatnonzero(data["pinch_normal"][2:].min(axis=1) <= 0.02)
		lift_collision = _collision_channels(data["contact_peaks"][2:])
		npz = out / "lift-window.npz"
		np.savez_compressed(npz, **data)
		self.report.update(
			prefilter_q5=lift_commands[:, 5].tolist() if lift_n else [],
			filtered_q5=data["q_cmd"][2 : 2 + lift_n, 5].tolist(),
			actual_peak=float(np.max(np.abs(data["vertical_acceleration"][2:12]))) if lift_n >= 10 else None,
			actual_lift_frames=lift_n,
			before_lift_min_pinch_n=float(data["pinch_normal"][1].min()),
			first_true_contact_gap=None if not len(lost) else int(lost[0]),
			lost_alarm_offset=(first["grasp_start"] + first["lift_end"] - frame)
			if first["lift_seg_reason"] == "brick_lost"
			else None,
			collision=bool(lift_collision),
			collision_channels=lift_collision,
			height_crossings=_height_crossings(data, lift_n),
			tape_sha256=digest(data),
		)
		return {
			"lift_collision": bool(lift_collision),
			"first_collision_channels": first_collision,
			"lift_pair": self.report,
		}

	def close(self, twin) -> None:
		if self.policy is not None:
			self.policy.predictor = self.remote
			self.remote.close()
		if twin is not None:
			if self.original_run is not None:
				del twin.run_segment
			twin.cell.close()
		self.original_run = self.kin = self.policy = self.remote = None


def run_trial(key, root: Path, url: str, cap: float | None, expected: dict | None) -> dict:
	condition, seed = key
	observer = LiftObserver(cap=cap, expected=expected)
	row = _trial((seed, condition, "candidate", root, url, "mujoco", True, False), observer=observer)
	row.setdefault("lift_collision", False)
	row.setdefault("lift_pair", None)
	return row
