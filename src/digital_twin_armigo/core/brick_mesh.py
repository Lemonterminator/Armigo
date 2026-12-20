"""Parametric toy-brick mesh: a hollow box with studs on top and tubes underneath.

Everything is computed from the brick size, the stud pitch and the nominal dimensions below, so the meshes in
``assets/meshes`` have no third-party source. ``scripts/sim/make_brick_meshes.py`` writes them. The mesh is closed, in
metres, centred on the brick body (studs above ``+size_z / 2``), with flat faces and smooth cylinders.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .constants import STUD_PITCH

STUD_RADIUS = 0.0048
STUD_HEIGHT = 0.0032
WALL = 0.0032
ROOF = 0.0032
TUBE_OUTER = 0.0065
TUBE_INNER = 0.0048
SEGMENTS = 48  # per circle; a multiple of 4, so neighbouring cells meet at the same points

Point = tuple[float, float, float]


@dataclass(frozen=True)
class BrickMesh:
	vertices: np.ndarray  # (V, 3) metres
	faces: np.ndarray  # (F, 3) vertex indices, counter-clockwise seen from outside
	normals: np.ndarray  # (F, 3, 3) one normal per face corner


class _Builder:
	def __init__(self) -> None:
		self._index: dict[tuple[int, int, int], int] = {}
		self.vertices: list[Point] = []
		self.faces: list[tuple[int, int, int]] = []
		self.normals: list[tuple[Point, Point, Point]] = []

	def _vertex(self, p: Sequence[float]) -> int:
		key = (round(p[0] * 1e9), round(p[1] * 1e9), round(p[2] * 1e9))
		if key not in self._index:
			self._index[key] = len(self.vertices)
			self.vertices.append((key[0] / 1e9, key[1] / 1e9, key[2] / 1e9))
		return self._index[key]

	def triangle(self, points: Sequence[Point], normals: Sequence[Point]) -> None:
		"""Add one triangle, wound so that it faces along its normals. Degenerate ones are dropped."""
		ids = [self._vertex(p) for p in points]
		if len(set(ids)) < 3:
			return
		a, b, c = (np.array(self.vertices[i]) for i in ids)
		order = (0, 1, 2) if float(np.dot(np.cross(b - a, c - a), np.sum(normals, axis=0))) > 0 else (0, 2, 1)
		self.faces.append((ids[order[0]], ids[order[1]], ids[order[2]]))
		self.normals.append((normals[order[0]], normals[order[1]], normals[order[2]]))

	def quad(self, points: Sequence[Point], normals: Sequence[Point]) -> None:
		for i, j, k in ((0, 1, 2), (0, 2, 3)):
			self.triangle([points[i], points[j], points[k]], [normals[i], normals[j], normals[k]])

	def strip(self, lower: list[Point], upper: list[Point], normal: Point) -> None:
		"""Flat wall between two parallel polylines that run in the same direction."""

		def along(line: list[Point]) -> list[float]:
			return [math.dist(line[0], p) for p in line]

		lo, up, i, j = along(lower), along(upper), 0, 0
		while i < len(lower) - 1 or j < len(upper) - 1:
			if j == len(upper) - 1 or (i < len(lower) - 1 and lo[i + 1] <= up[j + 1]):
				self.triangle([lower[i], lower[i + 1], upper[j]], [normal] * 3)
				i += 1
			else:
				self.triangle([lower[i], upper[j + 1], upper[j]], [normal] * 3)
				j += 1


def _cells(half: float, centres: list[float]) -> list[tuple[float, float, float]]:
	"""Split ``[-half, half]`` midway between the centres: ``(low, high, centre)`` for each."""
	cuts = [-half, *((a + b) / 2 for a, b in zip(centres, centres[1:], strict=False)), half]
	return [(cuts[i], cuts[i + 1], c) for i, c in enumerate(centres)]


def _centres(n: int) -> list[float]:
	return [(i - (n - 1) / 2) * STUD_PITCH for i in range(n)]


def _ring(cell_x: tuple[float, float, float], cell_y: tuple[float, float, float]) -> list[float]:
	"""Angles around a hole: evenly spaced ones plus the directions of the four cell corners."""
	(x0, x1, cx), (y0, y1, cy) = cell_x, cell_y
	angles = {round(2 * math.pi * k / SEGMENTS, 12) for k in range(SEGMENTS)}
	corners = [math.atan2(y - cy, x - cx) % (2 * math.pi) for x in (x0, x1) for y in (y0, y1)]
	for a in corners:  # a corner replaces an even angle that is almost the same
		angles = {b for b in angles if abs(b - a) > 1e-3} | {a}
	return sorted(angles)


def _to_edge(
	angle: float, cell_x: tuple[float, float, float], cell_y: tuple[float, float, float]
) -> tuple[float, float]:
	(x0, x1, cx), (y0, y1, cy) = cell_x, cell_y
	c, s = math.cos(angle), math.sin(angle)
	tx = math.inf if abs(c) < 1e-12 else ((x1 if c > 0 else x0) - cx) / c
	ty = math.inf if abs(s) < 1e-12 else ((y1 if s > 0 else y0) - cy) / s
	t = min(tx, ty)
	return cx + t * c, cy + t * s


def _plate_with_holes(
	b: _Builder, half: tuple[float, float], z: float, normal: Point, xs: list[float], ys: list[float], radius: float
) -> tuple[list[tuple[float, float, list[float]]], list[tuple[float, float]]]:
	"""Rectangle at height ``z`` with one round hole per centre. Returns the holes and the outline points."""
	holes, outline = [], []
	for cell_x in _cells(half[0], xs):
		for cell_y in _cells(half[1], ys):
			cx, cy, angles = cell_x[2], cell_y[2], _ring(cell_x, cell_y)
			holes.append((cx, cy, angles))
			edge = [_to_edge(a, cell_x, cell_y) for a in angles]
			rim = [(cx + radius * math.cos(a), cy + radius * math.sin(a)) for a in angles]
			for i in range(len(angles)):
				k = (i + 1) % len(angles)
				b.quad([(*rim[i], z), (*edge[i], z), (*edge[k], z), (*rim[k], z)], [normal] * 4)
			outline += edge
	return holes, outline


def _cylinder(
	b: _Builder, hole: tuple[float, float, list[float]], radius: float, z0: float, z1: float, sign: float
) -> None:
	cx, cy, angles = hole
	for i, a0 in enumerate(angles):
		a1 = angles[(i + 1) % len(angles)]
		p0, p1 = ((cx + radius * math.cos(a), cy + radius * math.sin(a)) for a in (a0, a1))
		n0, n1 = ((sign * math.cos(a), sign * math.sin(a), 0.0) for a in (a0, a1))
		b.quad([(*p0, z0), (*p1, z0), (*p1, z1), (*p0, z1)], [n0, n1, n1, n0])


def _disc(
	b: _Builder, hole: tuple[float, float, list[float]], radius: float, z: float, normal: Point, inner: float = 0.0
) -> None:
	cx, cy, angles = hole
	for i, a0 in enumerate(angles):
		a1 = angles[(i + 1) % len(angles)]
		o0, o1 = ((cx + radius * math.cos(a), cy + radius * math.sin(a), z) for a in (a0, a1))
		if inner > 0:
			i0, i1 = ((cx + inner * math.cos(a), cy + inner * math.sin(a), z) for a in (a0, a1))
			b.quad([i0, o0, o1, i1], [normal] * 4)
		else:
			b.triangle([(cx, cy, z), o0, o1], [normal] * 3)


def _side_walls(
	b: _Builder, half: tuple[float, float], z0: float, z1: float, outline: list[tuple[float, float]], sign: float
) -> None:
	"""Four vertical walls from the plain rectangle at ``z0`` to the outline points at ``z1``."""
	for axis in (0, 1):
		other = 1 - axis
		for side in (-1.0, 1.0):
			at = side * half[axis]
			run = sorted({round(p[other], 12) for p in outline if abs(p[axis] - at) < 1e-9})

			def point(v: float, z: float, at: float = at, axis: int = axis) -> Point:
				return (at, v, z) if axis == 0 else (v, at, z)

			normal = (sign * side, 0.0, 0.0) if axis == 0 else (0.0, sign * side, 0.0)
			b.strip([point(v, z0) for v in (-half[other], half[other])], [point(v, z1) for v in run], normal)


def brick_mesh(size: tuple[float, float, float]) -> BrickMesh:
	"""Closed mesh of a brick whose body has the full extents ``size`` (metres)."""
	nx, ny = round(size[0] / STUD_PITCH), round(size[1] / STUD_PITCH)
	if nx < 2 or ny < 2:
		raise ValueError(f"brick must be at least 2x2 studs, got {nx}x{ny} for size {size}")
	half, inner = (size[0] / 2, size[1] / 2), (size[0] / 2 - WALL, size[1] / 2 - WALL)
	top, bottom, ceiling = size[2] / 2, -size[2] / 2, size[2] / 2 - ROOF
	up, down = (0.0, 0.0, 1.0), (0.0, 0.0, -1.0)
	b = _Builder()

	studs, outline = _plate_with_holes(b, half, top, up, _centres(nx), _centres(ny), STUD_RADIUS)
	for hole in studs:
		_cylinder(b, hole, STUD_RADIUS, top, top + STUD_HEIGHT, 1.0)
		_disc(b, hole, STUD_RADIUS, top + STUD_HEIGHT, up)
	_side_walls(b, half, bottom, top, outline, 1.0)

	tubes, outline = _plate_with_holes(b, inner, ceiling, down, _centres(nx - 1), _centres(ny - 1), TUBE_OUTER)
	for hole in tubes:
		_cylinder(b, hole, TUBE_OUTER, bottom, ceiling, 1.0)
		_cylinder(b, hole, TUBE_INNER, bottom, ceiling, -1.0)
		_disc(b, hole, TUBE_OUTER, bottom, down, inner=TUBE_INNER)
		_disc(b, hole, TUBE_INNER, ceiling, down)
	_side_walls(b, inner, bottom, ceiling, outline, -1.0)

	corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
	for i, (ax, ay) in enumerate(corners):  # the rim the brick stands on
		bx, by = corners[(i + 1) % 4]
		ring = [(ax, ay, half), (bx, by, half), (bx, by, inner), (ax, ay, inner)]
		b.quad([(sx * h[0], sy * h[1], bottom) for sx, sy, h in ring], [down] * 4)
	return BrickMesh(np.array(b.vertices), np.array(b.faces), np.array(b.normals))


def to_obj(mesh: BrickMesh, name: str) -> str:
	"""Wavefront OBJ text (metres, Z up). The same mesh always gives the same text."""
	lines = ["# Generated by scripts/sim/make_brick_meshes.py (digital-twin-armigo)", f"o {name}"]
	lines += ["v {:.6f} {:.6f} {:.6f}".format(*(v + 0.0)) for v in mesh.vertices]
	index: dict[str, int] = {}
	faces = []
	for face, corner_normals in zip(mesh.faces, mesh.normals, strict=True):
		refs = []
		for v, n in zip(face, corner_normals, strict=True):
			text = "vn {:.4f} {:.4f} {:.4f}".format(*(np.round(n, 4) + 0.0))
			refs.append(f"{v + 1}//{index.setdefault(text, len(index) + 1)}")
		faces.append("f " + " ".join(refs))
	return "\n".join([*lines, *index, *faces]) + "\n"
