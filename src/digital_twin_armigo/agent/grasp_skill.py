"""Grasp as a skill of its own, with exchangeable backends (step-MCP tool ``grasp``).

Until now the grasp ran inside ``present_bottom`` / ``place`` whenever the brick was not held. ``grasp`` exposes it so
an orchestrating agent can call it, read the outcome and decide (inspect, retry, give up) before carrying the brick.
``present_bottom`` and ``place`` still grasp on their own if nothing is held, so older clients are unaffected.

A backend is a callable ``backend(twin) -> error | None`` on a :class:`~.twin_mujoco.TwinMujoco` whose arm is free and
whose brick is on the table. On success it must leave the brick lifted in the gripper and ``twin.held`` set to
``(q_lift, roll)`` (the lifted joint pose and the wrist roll of the grasp), as ``TwinMujoco._grasp`` does; on failure
it returns an error code (``BRICK_LOST``, ``BRICK_NOT_FOUND``, ...) and the usual recover choices apply.

- ``expert``: the scripted grasp (``TwinMujoco._grasp``: perceive, plan on the perceived pose, wrist checkpoints of
  the configured ``motion``, close, lift).
- ``act``: reserved for the learned visuomotor policy (``scripts/vla/reverse_grasp_demos.py`` teacher data); register
  it with :func:`register_grasp_backend` once a trained checkpoint exists. Its outcome is judged by the same sensors.

The tool result is built from sensor readings only (gripper position and effort, whether the twin believes it holds
the brick), never from the backend's own claim, so a learned backend cannot report a grasp it did not make.
"""

from __future__ import annotations

from collections.abc import Callable

GraspBackend = Callable[[object], "str | None"]

GRASP_BACKENDS: dict[str, GraspBackend] = {}
RESERVED_BACKENDS = ("act",)


def register_grasp_backend(name: str, backend: GraspBackend) -> None:
	"""Make ``backend`` available to the ``grasp`` skill under ``name`` (replaces an earlier registration)."""
	if not name or not callable(backend):
		raise ValueError("a grasp backend needs a name and a callable")
	GRASP_BACKENDS[name] = backend


def grasp_backend(name: str) -> GraspBackend:
	if name in GRASP_BACKENDS:
		return GRASP_BACKENDS[name]
	if name in RESERVED_BACKENDS:
		raise ValueError(f"grasp backend {name!r} is not available yet (no trained policy is registered)")
	raise ValueError(f"grasp backend must be one of {sorted(GRASP_BACKENDS)}")


def _expert(twin) -> str | None:
	return twin._grasp()


register_grasp_backend("expert", _expert)
