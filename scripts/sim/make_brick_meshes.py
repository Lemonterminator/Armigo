"""Write the brick meshes of ``assets/meshes`` from ``core.brick_mesh``.

``python scripts/sim/make_brick_meshes.py`` rewrites the three OBJ files; ``--stl DIR`` also writes binary STL files in
millimetres at half size, i.e. with the 8 mm stud pitch of small bricks (the Blender brick showcase reads those).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from digital_twin_armigo.core.brick_mesh import BrickMesh, brick_mesh, to_obj
from digital_twin_armigo.core.constants import DUPLO_2X2, DUPLO_2X3, DUPLO_2X4

SIZES = {"duplo_2x2": DUPLO_2X2, "duplo_2x3": DUPLO_2X3, "duplo_2x4": DUPLO_2X4}

STL_SCALE = 0.5


def stl_bytes(mesh: BrickMesh) -> bytes:
	tri = (mesh.vertices[mesh.faces] * 1000 * STL_SCALE).astype("<f4")
	normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
	normal /= np.linalg.norm(normal, axis=1, keepdims=True)
	rows = np.zeros(len(tri), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
	rows["n"], rows["v"] = normal, tri
	return b"digital-twin-armigo generated brick".ljust(80, b" ") + np.uint32(len(tri)).tobytes() + rows.tobytes()


def main() -> None:
	ap = argparse.ArgumentParser(description=__doc__)
	ap.add_argument("--out", type=Path, default=ROOT / "assets" / "meshes")
	ap.add_argument("--stl", type=Path, help="also write <name>.stl (mm, half size) into this folder")
	args = ap.parse_args()
	for name, size in SIZES.items():
		mesh = brick_mesh(size)
		(args.out / f"{name}.obj").write_bytes(to_obj(mesh, name).encode("utf-8"))
		if args.stl:
			args.stl.mkdir(parents=True, exist_ok=True)
			(args.stl / f"{name}.stl").write_bytes(stl_bytes(mesh))
		print(f"{name}: {len(mesh.vertices)} vertices, {len(mesh.faces)} triangles")


if __name__ == "__main__":
	main()
