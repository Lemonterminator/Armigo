"""Contact / gripper domain randomisation for the MuJoCo cell (off by default).

Why: the ACT grasp policy is trained and scored in MuJoCo, whose contacts are soft (solref 0.01 s) and forgive a
3-10 mm off-centre approach; PhysX contacts are rigid and a grazing jaw produces tens of newtons that shove the brick
away (``results/act_grasp_isaac_cross_engine_400_2026-11-28``). This module perturbs, per episode, the contact
softness (jaw / brick ``solref`` time constant and ``solimp``), surface friction, and the gripper's closing
force / stiffness / damping / closing speed, with ranges that reach the PhysX-like (hard, strong) end.

Nothing here runs unless a cell is built with ``contact_dr=<ContactDR>`` (or through a :class:`ContactDRFactory`), so
the default cell, and every old evaluation, is bit-identical to before.

The sample is a pure function of ``(config, seed)``; :class:`ContactDRFactory` derives the seed from the layout, so
every rollout of a shared prefix (GRPO group) sees the same physics and a re-run of a seed reproduces it.
"""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from .scene import SUBSTEPS

# Nominal values in the models (assets/so101_mjcf/so101.xml jaw class; scene._brick).
NOMINAL_JAW_TC = 0.01
NOMINAL_BRICK_TC = 0.009
NOMINAL_SOLIMP = (0.9, 0.95, 0.001)
HARD_SOLIMP = (0.99, 0.999, 0.0003)
# A solref time constant below ~2 physics steps is unstable in MuJoCo (docs: timeconst >= 2 * timestep).
MIN_TC = 2.2 * (1.0 / 30.0 / SUBSTEPS)


@dataclass(frozen=True)
class ContactDR:
	"""One episode's perturbation. All scales are multiplicative on the model's nominal value (1.0 = unchanged)."""

	contact_tc_scale: float = 1.0  # jaw + brick solref time constant (< 1 is stiffer)
	solimp_hard: float = 0.0  # 0 nominal solimp, 1 the HARD_SOLIMP end (stiffer impedance, narrower width)
	pad_friction_scale: float = 1.0  # jaw geoms' sliding friction
	brick_friction_scale: float = 1.0  # brick collision box friction
	gripper_kp_scale: float = 1.0  # gripper position-actuator stiffness
	gripper_effort_scale: float = 1.0  # gripper force range
	gripper_damping_scale: float = 1.0  # gripper actuator damping (kv)
	close_rate_rad_per_frame: float | None = None  # cap on how fast the gripper command may decrease; None: no cap

	def as_dict(self) -> dict[str, Any]:
		return asdict(self)

	@property
	def is_identity(self) -> bool:
		return self == ContactDR()


@dataclass(frozen=True)
class ContactDRConfig:
	"""Ranges the per-episode :class:`ContactDR` is drawn from (log-uniform for scales, uniform for the rest)."""

	enabled: bool = False
	tc_scale: tuple[float, float] = (0.45, 1.5)
	solimp_hard: tuple[float, float] = (0.0, 1.0)
	pad_friction: tuple[float, float] = (0.7, 1.4)
	brick_friction: tuple[float, float] = (0.8, 1.25)
	gripper_kp: tuple[float, float] = (0.7, 3.0)
	gripper_effort: tuple[float, float] = (0.8, 3.5)
	gripper_damping: tuple[float, float] = (0.6, 2.0)
	close_rate_prob: float = 0.4  # probability that a closing-speed cap is drawn
	close_rate: tuple[float, float] = (0.06, 0.25)  # rad per frame (the arm's velocity limit is 0.18)

	def sample(self, seed: int) -> ContactDR:
		if not self.enabled:
			return ContactDR()
		rng = np.random.default_rng(int(seed) & 0xFFFFFFFFFFFF)

		def logu(lohi: tuple[float, float]) -> float:
			return float(math.exp(rng.uniform(math.log(lohi[0]), math.log(lohi[1]))))

		rate = float(rng.uniform(*self.close_rate)) if rng.random() < self.close_rate_prob else None
		return ContactDR(
			contact_tc_scale=logu(self.tc_scale),
			solimp_hard=float(rng.uniform(*self.solimp_hard)),
			pad_friction_scale=logu(self.pad_friction),
			brick_friction_scale=logu(self.brick_friction),
			gripper_kp_scale=logu(self.gripper_kp),
			gripper_effort_scale=logu(self.gripper_effort),
			gripper_damping_scale=logu(self.gripper_damping),
			close_rate_rad_per_frame=rate,
		)


PRESETS: dict[str, ContactDRConfig] = {
	"off": ContactDRConfig(),
	# Spans nominal MuJoCo up to PhysX-like (stiff, hard, strong gripper): the training / robustness-eval setting.
	"wide": ContactDRConfig(enabled=True),
	# Only the hard end: a stress test (every episode at least 1.6x stiffer than nominal, hard solimp).
	"hard": ContactDRConfig(
		enabled=True,
		tc_scale=(0.45, 0.65),
		solimp_hard=(0.7, 1.0),
		gripper_kp=(1.5, 3.0),
		gripper_effort=(1.5, 3.5),
	),
}


def layout_seed(layout: Any, salt: int = 0) -> int:
	"""A stable integer from the parts of a layout that identify the episode (brick pose, bowls, defect seed)."""
	key = struct.pack(
		"<9d",
		*layout.brick_xy,
		float(layout.brick_yaw_deg),
		*layout.green,
		*layout.pink,
		float(layout.defect_seed),
		float(salt),
	)
	return int.from_bytes(hashlib.sha1(key).digest()[:6], "little")


def apply_contact_dr(cell: Any, dr: ContactDR) -> None:
	"""Perturb a compiled :class:`~.cell.Cell` in place (called by ``Cell.__init__`` after the physics spec)."""
	import mujoco

	m = cell.model
	jaws = sorted(cell.fixed_jaw_geoms | cell.moving_jaw_geoms)
	solimp = np.array(NOMINAL_SOLIMP) + dr.solimp_hard * (np.array(HARD_SOLIMP) - np.array(NOMINAL_SOLIMP))
	for g in jaws:
		m.geom_solref[g, 0] = max(MIN_TC, m.geom_solref[g, 0] * dr.contact_tc_scale)
		m.geom_solimp[g, :3] = solimp
		m.geom_friction[g, 0] *= dr.pad_friction_scale
	for g in cell.brick_geoms:
		if m.geom_contype[g] != 0:  # the visual mesh does not collide
			m.geom_solref[g, 0] = max(MIN_TC, m.geom_solref[g, 0] * dr.contact_tc_scale)
			m.geom_solimp[g, :3] = solimp
			m.geom_friction[g, 0] *= dr.brick_friction_scale
	act = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper")
	kp = m.actuator_gainprm[act, 0] * dr.gripper_kp_scale
	kv = -m.actuator_biasprm[act, 2] * dr.gripper_damping_scale
	m.actuator_gainprm[act, 0] = kp
	m.actuator_biasprm[act, 1] = -kp
	m.actuator_biasprm[act, 2] = -kv
	m.actuator_forcerange[act] = m.actuator_forcerange[act] * dr.gripper_effort_scale
	cell.contact_dr = dr
	cell.close_rate_rad_per_frame = dr.close_rate_rad_per_frame


@dataclass(frozen=True)
class ContactDRFactory:
	"""``cell_factory`` for the twin: builds a :class:`~.cell.Cell` whose :class:`ContactDR` is sampled from the layout.

	A frozen dataclass of plain fields, so it pickles into worker processes."""

	config: ContactDRConfig = field(default_factory=lambda: PRESETS["wide"])
	salt: int = 0

	def __call__(self, layout: Any, menagerie: Any, **kwargs: Any) -> Any:
		from .cell import Cell

		if not self.config.enabled:
			return Cell(layout, menagerie, **kwargs)
		return Cell(layout, menagerie, contact_dr=self.config.sample(layout_seed(layout, self.salt)), **kwargs)

