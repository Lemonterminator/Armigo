"""Controller-perceived grasp prior for the grasp-only ACT (docs/vla/ACT_GRASP_PLAN_FINAL_2026-11-27.md §4.2).

The prior is the brick-centre pose the controller hands over before the ``grasp`` segment, fed to ACT as its own
encoder token (``observation.grasp_prior``), 6 values::

	[x, y, z (m, base frame), sin(k*yaw), cos(k*yaw), valid]

``k`` folds the footprint symmetry (k=4 square, k=2 oblong). ``valid=0`` zeroes the other five values.

Sources (recorded per episode in ``meta/grasp_prior.json``, never fed to the model):
- ``synthetic_truth``: reverse demos only know the truth; the training prior is truth plus one sampled bias.
- ``perceived``: agent windows, the last ``brick_perceived`` event before the grasp (not wired yet).

The bias is drawn once per sample from a mixture fitted to the pool's hand-over errors (plan §2.2: fixed median
1.71 mm / p90 3.40, recal 1.51 / 3.12, drift 0.61 / 2.35) plus a stress tail. The student is a single-frame
policy, so one draw per sample has the same distribution as one draw per grasp.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

PRIOR_FIELD = "observation.grasp_prior"
PRIOR_DIM = 6
SIDECAR_NAME = "grasp_prior.json"
SIDECAR_SCHEMA = "armigo-grasp-prior/v1"


def symmetry_k(square: bool) -> int:
	return 4 if square else 2


def encode_prior(xyz: np.ndarray | list[float], yaw_rad: float, square: bool, valid: bool = True) -> np.ndarray:
	"""Raw (unnormalised) prior vector; the model normalises xyz with its stored training statistics."""
	if not valid:
		return np.zeros(PRIOR_DIM, dtype=np.float32)
	k = symmetry_k(square)
	x, y, z = (float(v) for v in xyz)
	return np.array([x, y, z, math.sin(k * yaw_rad), math.cos(k * yaw_rad), 1.0], dtype=np.float32)


@dataclass(frozen=True)
class NoiseComponent:
	"""One mixture component. ``radius`` either ``("rayleigh", sigma_mm)`` or ``("uniform", lo_mm, hi_mm)``."""

	weight: float
	radius: tuple
	yaw_sigma_deg: float = 0.0
	z_sigma_mm: float = 0.0
	invalid: bool = False


@dataclass(frozen=True)
class PriorNoise:
	name: str
	components: tuple[NoiseComponent, ...] = field(default_factory=tuple)

	def as_dict(self) -> dict[str, Any]:
		return asdict(self)


# Nominal: Rayleigh sigma 1.35 mm gives median 1.59 / p90 2.90 mm, between the fixed and recal pools. Medium covers
# the 2-6 mm shoulder (1,621 / 5,972 pool windows are > 2 mm); tail: 6-12 mm or no prior at all (plan §4.4).
PRIOR_NOISE_PRESETS: dict[str, PriorNoise] = {
	"none": PriorNoise("none", (NoiseComponent(1.0, ("rayleigh", 0.0)),)),
	"plan-v2": PriorNoise(
		"plan-v2",
		(
			NoiseComponent(0.50, ("rayleigh", 1.35), yaw_sigma_deg=1.5, z_sigma_mm=1.0),
			NoiseComponent(0.35, ("uniform", 2.0, 6.0), yaw_sigma_deg=3.0, z_sigma_mm=1.5),
			NoiseComponent(0.10, ("uniform", 6.0, 12.0), yaw_sigma_deg=6.0, z_sigma_mm=2.0),
			NoiseComponent(0.05, ("rayleigh", 0.0), invalid=True),
		),
	),
	# Ablation: the exact pose, plus plan-v2's 5 % withheld so a valid=0 control stays in distribution.
	"clean": PriorNoise(
		"clean",
		(
			NoiseComponent(0.95, ("rayleigh", 0.0)),
			NoiseComponent(0.05, ("rayleigh", 0.0), invalid=True),
		),
	),
}


def resolve_noise(spec: str | PriorNoise | None) -> PriorNoise:
	if spec is None:
		return PRIOR_NOISE_PRESETS["none"]
	if isinstance(spec, PriorNoise):
		return spec
	if spec not in PRIOR_NOISE_PRESETS:
		raise ValueError(f"unknown prior noise preset {spec!r}; choose from {sorted(PRIOR_NOISE_PRESETS)}")
	return PRIOR_NOISE_PRESETS[spec]


def sample_bias(rng: np.random.Generator, noise: PriorNoise) -> tuple[np.ndarray, float, bool, int]:
	"""Draw ``(dxyz_m, dyaw_rad, valid, component_index)``."""
	w = np.array([c.weight for c in noise.components], dtype=np.float64)
	ci = int(rng.choice(len(w), p=w / w.sum()))
	c = noise.components[ci]
	if c.invalid:
		return np.zeros(3), 0.0, False, ci
	kind = c.radius[0]
	if kind == "rayleigh":
		dxy = rng.normal(0.0, float(c.radius[1]), size=2)
	elif kind == "uniform":
		r = rng.uniform(float(c.radius[1]), float(c.radius[2]))
		a = rng.uniform(0.0, 2.0 * math.pi)
		dxy = np.array([r * math.cos(a), r * math.sin(a)])
	else:
		raise ValueError(f"unknown radius kind {kind!r}")
	dz = rng.normal(0.0, c.z_sigma_mm) if c.z_sigma_mm > 0 else 0.0
	dyaw = math.radians(rng.normal(0.0, c.yaw_sigma_deg)) if c.yaw_sigma_deg > 0 else 0.0
	return np.array([dxy[0], dxy[1], dz]) * 1e-3, dyaw, True, ci


def noisy_prior(entry: Mapping[str, Any], rng: np.random.Generator | None, noise: PriorNoise) -> np.ndarray:
	"""Prior vector for one sidecar entry, biased by one draw (``rng=None``: the entry as is)."""
	xyz = np.asarray(entry["position_m"], dtype=np.float64)
	yaw = math.radians(float(entry["yaw_deg"]))
	valid = bool(entry.get("valid", True))
	if rng is not None and valid:
		dxyz, dyaw, ok, _ = sample_bias(rng, noise)
		if not ok:
			return encode_prior(xyz, yaw, bool(entry["square"]), valid=False)
		xyz = xyz + dxyz
		yaw = yaw + dyaw
	return encode_prior(xyz, yaw, bool(entry["square"]), valid=valid)


def load_sidecar(root: str | Path) -> dict[int, dict[str, Any]]:
	path = Path(root) / "meta" / SIDECAR_NAME
	if not path.exists():
		raise FileNotFoundError(f"{path} missing: build it with scripts/vla/build_grasp_prior_sidecar.py")
	doc = json.loads(path.read_text(encoding="utf-8"))
	if doc.get("schema") != SIDECAR_SCHEMA:
		raise ValueError(f"{path}: schema {doc.get('schema')!r} != {SIDECAR_SCHEMA!r}")
	return {int(e["episode_index"]): e for e in doc["episodes"]}


def xyz_stats(entries: Mapping[int, Mapping[str, Any]], min_std_m: float = 0.005) -> tuple[np.ndarray, np.ndarray]:
	"""Per-axis mean/std of the valid entries' positions (training split only).

	The std is floored at ``min_std_m``: the resting height is the same for every brick, and a raw std near zero
	would blow the z bias up to thousands of units."""
	xyz = np.array([e["position_m"] for e in entries.values() if e.get("valid", True)], dtype=np.float64)
	if len(xyz) == 0:
		raise ValueError("no valid grasp-prior entries to fit statistics on")
	return xyz.mean(axis=0).astype(np.float32), np.maximum(xyz.std(axis=0), min_std_m).astype(np.float32)
