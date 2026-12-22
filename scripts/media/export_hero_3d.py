"""Export the hero clip as a 3D scene for the browser: welded meshes per body and colour, and the body poses over time.

Reads the ``hero_track.npz`` that ``render_isaac_hero.py film`` saved (joint angles and brick pose of the Isaac run) and
replays it through the MuJoCo model's kinematics. Writes ``meshes.npz``-like raw files for ``build.mjs``.

	.venv/Scripts/python scripts/media/export_hero_3d.py --track DIR/hero_track.npz \\
	  --out DIR3D/raw
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_isaac_hero as hero

from digital_twin_armigo.mujoco_cell._mj import mujoco

VISUAL_GROUPS = (0, 1, 2)


def geom_mesh(m, g):
	"""Vertices (body frame) and triangles of a mesh or box geom."""
	kind = m.geom_type[g]
	if kind == mujoco.mjtGeom.mjGEOM_MESH:
		k = m.geom_dataid[g]
		v = m.mesh_vert[m.mesh_vertadr[k] : m.mesh_vertadr[k] + m.mesh_vertnum[k]].astype(np.float64)
		f = m.mesh_face[m.mesh_faceadr[k] : m.mesh_faceadr[k] + m.mesh_facenum[k]].astype(np.int64)
	elif kind == mujoco.mjtGeom.mjGEOM_BOX:
		h = m.geom_size[g]
		v = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float) * h
		f = np.array(
			[
				[0, 1, 3],
				[0, 3, 2],
				[4, 6, 7],
				[4, 7, 5],
				[0, 4, 5],
				[0, 5, 1],
				[2, 3, 7],
				[2, 7, 6],
				[0, 2, 6],
				[0, 6, 4],
			]
			+ [[1, 5, 7], [1, 7, 3]]
		)
	else:
		return None
	r = np.zeros(9)
	mujoco.mju_quat2Mat(r, m.geom_quat[g])
	return v @ r.reshape(3, 3).T + m.geom_pos[g], f


def weld(v, f):
	_, first, inv = np.unique(np.round(v * 1e5).astype(np.int64), axis=0, return_index=True, return_inverse=True)
	f = inv.reshape(-1)[f]
	ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
	return v[first], f[ok]


def main():
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("--track", type=Path, required=True)
	ap.add_argument("--out", type=Path, required=True)
	ap.add_argument("--every", type=int, default=4, help="keep every n-th 30 Hz frame; the page interpolates")
	a = ap.parse_args()
	a.out.mkdir(parents=True, exist_ok=True)
	track = np.load(a.track)
	look = hero.LOOKS["slate"]
	cell = hero.mujoco_cell(hero.make_layout(hero.START["top"], hero.START["front"], look))
	m = cell.model
	parts: dict = {}
	for g in range(m.ngeom):
		if m.geom_group[g] not in VISUAL_GROUPS or m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
			continue
		got = geom_mesh(m, g)
		name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or "world"
		gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
		mat = m.geom_matid[g]
		rgba = m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[g]
		print(name, gname, m.geom_type[g], rgba.round(2), None if got is None else len(got[1]))
		if got is None or rgba[3] < 0.5:
			continue
		parts.setdefault((name, tuple(float(round(c, 3)) for c in rgba[:3])), []).append(got)
	index = []
	for n, ((body, rgb), items) in enumerate(parts.items()):
		off, vs, fs = 0, [], []
		for v, f in items:
			vs.append(v)
			fs.append(f + off)
			off += len(v)
		v, f = weld(np.concatenate(vs), np.concatenate(fs))
		v.astype("<f4").tofile(a.out / f"{n}.pos")
		f.astype("<u4").tofile(a.out / f"{n}.idx")
		index.append({"id": n, "body": body, "rgb": rgb, "verts": len(v), "tris": len(f)})
	bodies = [b for b in dict.fromkeys(i["body"] for i in index) if b != "world"]
	keep = list(range(0, len(track["q"]), a.every))
	poses = np.zeros((len(keep), len(bodies), 7), dtype=np.float32)
	ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in bodies]
	for k, i in enumerate(keep):
		cell.data.qpos[cell.qadr] = track["q"][i]
		x, y, z, w = track["quat"][i]
		cell.data.qpos[cell.brick_qadr : cell.brick_qadr + 7] = [*track["brick"][i], w, x, y, z]
		mujoco.mj_kinematics(m, cell.data)
		poses[k, :, :3] = cell.data.xpos[ids]
		poses[k, :, 3:] = cell.data.xquat[ids][:, [1, 2, 3, 0]]
	for k in range(1, len(keep)):  # keep neighbouring quaternions on one side, so the page can interpolate
		flip = (poses[k, :, 3:] * poses[k - 1, :, 3:]).sum(-1) < 0
		poses[k, flip, 3:] *= -1
	still = [b for j, b in enumerate(bodies) if np.ptp(poses[:, j], axis=0).max() < 1e-5]
	poses.astype("<f4").tofile(a.out / "poses.f32")
	stages = [str(s) for s in track["stage"]]
	marks = [[i, s] for i, s in enumerate(stages) if i == 0 or s != stages[i - 1]]
	meta = {"parts": index, "bodies": bodies, "still": still, "frames": len(keep), "every": a.every, "marks": marks}
	(a.out / "meta.json").write_text(json.dumps(meta, indent=1))
	print(json.dumps(meta))
	cell.close()


if __name__ == "__main__":
	main()
