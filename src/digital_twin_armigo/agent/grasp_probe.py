"""Per-rollout probe of how well the jaws are centred on the brick when the gripper starts to close.

The ACT policy approaches 3-10 mm off-centre in xy where the scripted grasp is within 2 mm. MuJoCo's soft contacts
forgive that; PhysX's rigid ones do not (``results/act_grasp_isaac_cross_engine_400_2026-11-28``). The probe measures
the quantity on simulator truth, from the twin's per-frame hook (``twin.on_frame``), so it can be logged, scored and
used as a reward term (``vla/grpo.py::RewardConfig.center_*``):

* at the first frame the gripper command goes below ``CLOSED_CMD_RAD``: the horizontal TCP -> brick-centre offset,
  split along the jaw opening axis (``along``, fixed jaw -> moving jaw) and across it (``across``), and how far the
  brick has been pushed from where the grasp started (``shift``);
* the peak jaw -> brick contact force before that frame (a grazing descent) and after it (the pinch).
"""

from __future__ import annotations

from typing import Any

import numpy as np

# Offset along the jaw opening axis is largely harmless (the moving jaw sweeps the brick to the fixed jaw; the r1 policy
# closes 5-6 mm off along it and is the most robust arm in Isaac); the across-axis offset puts the brick on a pad edge.
# ``eff_offset_mm`` counts the across component fully and the along component only beyond ALONG_FREE_MM.
ALONG_FREE_MM = 6.0
CLOSED_CMD_RAD = 0.3  # same threshold as agent.act_grasp.CLOSED_CMD_RAD (a command below this is a closing gripper)


class CenteringProbe:
	"""Install with ``twin.on_frame = probe`` after the prefix and ``probe.reset()`` right before each grasp."""

	def __init__(self) -> None:
		self.reset()

	def reset(self) -> None:
		self._xy0: np.ndarray | None = None
		self.at_close: dict[str, float] | None = None
		self.pre_close_peak_n = 0.0
		self.post_close_peak_n = 0.0
		self.max_shift_mm = 0.0

	def __call__(self, twin: Any) -> None:
		cell = twin.cell
		d = cell.data
		brick = d.xpos[cell.brick_body]
		if self._xy0 is None:
			self._xy0 = brick[:2].copy()
		shift = float(np.linalg.norm(brick[:2] - self._xy0)) * 1000.0
		self.max_shift_mm = max(self.max_shift_mm, shift)
		force = max(cell.jaw_forces())
		if self.at_close is not None:
			self.post_close_peak_n = max(self.post_close_peak_n, float(force))
			return
		self.pre_close_peak_n = max(self.pre_close_peak_n, float(force))
		if float(d.ctrl[5]) >= CLOSED_CMD_RAD:
			return
		tcp = d.site_xpos[cell.site]
		off = (brick - tcp)[:2]
		axis = (d.xipos[cell.jaw_body] - tcp)[:2]
		axis = axis / max(float(np.linalg.norm(axis)), 1e-9)
		along = float(off @ axis)
		across = float(off @ np.array([-axis[1], axis[0]]))
		self.at_close = {
			"offset_mm": float(np.linalg.norm(off)) * 1000.0,
			"along_mm": along * 1000.0,
			"across_mm": across * 1000.0,
			"eff_offset_mm": float(np.hypot(across * 1000.0, max(abs(along) * 1000.0 - ALONG_FREE_MM, 0.0))),
			"shift_mm": shift,
			"tcp_z_over_brick_mm": float(tcp[2] - brick[2]) * 1000.0,
		}

	def summary(self) -> dict[str, Any]:
		return {
			"closed": self.at_close is not None,
			**(self.at_close or {}),
			"pre_close_peak_n": self.pre_close_peak_n,
			"post_close_peak_n": self.post_close_peak_n,
			"max_shift_mm": self.max_shift_mm,
		}
