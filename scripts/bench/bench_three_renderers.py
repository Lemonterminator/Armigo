"""Controlled 3-renderer × 3-neural-network experiment: MuJoCo vs Isaac (Real-Time) vs Isaac+RTX (PathTracing).

Identical 3D poses, cameras, depth, proprioception, instructions and noise seeds are evaluated across three frozen
neural models covering perception, reactive manipulation and instruction-conditioned VLA:

1. CrossNet (LoRA WideResNet-50-2 defect detector, 256×256 top crop)
2. ACT (frozen v3 grasp policy, 16 val layouts × 10 anchor frames = 160 states)
3. SmolVLA P1 + DSRL (frozen 451M VLA + noise-space RL actor, 16 confirm400 starts × 2 instructions = 32 queries)

Four stages across three Python environments:

	.venv/Scripts/python.exe scripts/bench/bench_three_renderers.py record --run <scratch>/three-renderer-eval-2026-12-18
	<isaac python> scripts/bench/bench_three_renderers.py render --run <scratch>/three-renderer-eval-2026-12-18 --mode isaac_rt
	<isaac python> scripts/bench/bench_three_renderers.py render --run <scratch>/three-renderer-eval-2026-12-18 --mode isaac_rtx --spp 64
	.venv/Scripts/python.exe scripts/bench/bench_three_renderers.py predict --run <scratch>/three-renderer-eval-2026-12-18 --model crossnet
	<lerobot python> scripts/bench/bench_three_renderers.py predict --run <scratch>/three-renderer-eval-2026-12-18 --model act
	<lerobot python> scripts/bench/bench_three_renderers.py predict --run <scratch>/three-renderer-eval-2026-12-18 --model smolvla
	.venv/Scripts/python.exe scripts/bench/bench_three_renderers.py report --run <scratch>/three-renderer-eval-2026-12-18 --out results/three-renderer-eval-2026-12-18 --figure showcase/media/three_renderer_compare.png
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
	sys.path.insert(0, str(ROOT / "src"))

from digital_twin_armigo.core.local_paths import local_path
from digital_twin_armigo.core.crop import square_crop

WIDTH, HEIGHT = 640, 480
TOP_CROP = (96, 0, 512, 416)
CROP_PAD = 0.25
CROP_SIZE = 256

DEFAULT_ACT_RUN = local_path("scratch", "act-rtx-zeroshot/run-01")
DEFAULT_ACT_CKPT = local_path("scratch", "s11v2-fit30k/best")
DEFAULT_CROSSNET_SPEC = ROOT / "results/agent-bench/sup-v7bot-local.json"
DEFAULT_SMOLVLA_CKPT = local_path("scratch", "smolvla-sort-2026-12-02/bc_v3/bc_base_train512_10k/last")
DEFAULT_DSRL_ACTOR = local_path("scratch", "smolvla-sort-2026-12-02/dsrl/eval_dev400c/actor_run2_final.npz")
DEFAULT_CONFIRM_STARTS = local_path("scratch", "smolvla-sort-2026-12-02/starts/confirm400")
DEFAULT_TOP_CAM = ROOT / "config/sim/top_camera_joint.json"


# -------------------------------------------------------------------------------------- MuJoCo scene extraction


def _scene_nodes(cell, mesh_dir: Path) -> tuple[list[int], list[dict[str, Any]]]:
	from digital_twin_armigo.mujoco_cell._mj import mujoco

	m = cell.model
	geoms = [g for g in range(m.ngeom) if int(m.geom_group[g]) in (0, 1, 2)]
	nodes: list[dict[str, Any]] = []
	mesh_dir.mkdir(parents=True, exist_ok=True)
	for g in geoms:
		kind = mujoco.mjtGeom(int(m.geom_type[g])).name.removeprefix("mjGEOM_").lower()
		mat = int(m.geom_matid[g])
		rgba = np.array(m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[g], dtype=float)
		tex = int(m.mat_texid[mat][1]) if mat >= 0 else -1
		if tex >= 0:
			adr = int(m.tex_adr[tex])
			n = int(m.tex_width[tex]) * int(m.tex_height[tex]) * int(m.tex_nchannel[tex])
			pix = m.tex_data[adr : adr + n].reshape(-1, int(m.tex_nchannel[tex]))[:, :3].astype(float) / 255.0
			rgba[:3] *= pix.mean(axis=0)
		node: dict[str, Any] = {
			"id": f"geom_{g}",
			"name": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom_{g}",
			"type": kind,
			"size": [float(v) for v in m.geom_size[g]],
			"color": [float(v) for v in rgba],
		}
		if kind == "mesh":
			i = int(m.geom_dataid[g])
			va, vn, fa, fn = (int(v[i]) for v in (m.mesh_vertadr, m.mesh_vertnum, m.mesh_faceadr, m.mesh_facenum))
			verts = np.ascontiguousarray(m.mesh_vert[va : va + vn], dtype=np.float32)
			faces = np.ascontiguousarray(m.mesh_face[fa : fa + fn], dtype=np.int32)
			key = hashlib.sha1(verts.tobytes() + faces.tobytes()).hexdigest()[:16]
			mpath = mesh_dir / f"{key}.npz"
			if not mpath.exists():
				tmp = mesh_dir / f"{key}.{os.getpid()}.tmp.npz"
				np.savez_compressed(tmp, vertices=verts, faces=faces)
				try:
					os.replace(tmp, mpath)
				except PermissionError:
					tmp.unlink(missing_ok=True)
			node["mesh"] = key
		nodes.append(node)
	return geoms, nodes


def _camera_fovy(m, cid: int) -> float:
	sensor, intr = m.cam_sensorsize[cid], m.cam_intrinsic[cid]
	if sensor[1] > 0 and intr[1] > 0:
		return float(np.degrees(2.0 * np.arctan(sensor[1] / (2.0 * intr[1]))))
	return float(m.cam_fovy[cid])


def _geom_poses(cell, d, geoms: list[int], camera: str) -> tuple[np.ndarray, np.ndarray]:
	from digital_twin_armigo.mujoco_cell._mj import mujoco

	poses = np.empty((len(geoms), 7), dtype=np.float64)
	for i, g in enumerate(geoms):
		quat = np.empty(4)
		mujoco.mju_mat2Quat(quat, d.geom_xmat[g])
		poses[i] = (*d.geom_xpos[g], *quat[[1, 2, 3, 0]])
	cid = cell.camera_id(camera)
	quat = np.empty(4)
	mujoco.mju_mat2Quat(quat, d.cam_xmat[cid])
	return poses, np.array([*d.cam_xpos[cid], *quat[[1, 2, 3, 0]]], dtype=np.float64)


# -------------------------------------------------------------------------------------- record (.venv)


def _record_crossnet(run: Path, n: int, seed: int) -> None:
	from digital_twin_armigo.core.camera import CameraPose
	from digital_twin_armigo.core.constants import REST_U, SO101_MJCF_DIR
	from digital_twin_armigo.core.joints import normalized_to_rad
	from digital_twin_armigo.core.physics import load_physics_spec
	from digital_twin_armigo.mujoco_cell import Cell
	from digital_twin_armigo.mujoco_cell.inspection_views import _brick_bbox, _render_rgb
	from digital_twin_armigo.mujoco_cell.layout import sample_layout
	from digital_twin_armigo.mujoco_cell.scene import DEFECT_KINDS

	out_dir = run / "crossnet" / "states"
	out_dir.mkdir(parents=True, exist_ok=True)
	mesh_dir = run / "meshes"
	top_cam = CameraPose(**json.loads(DEFAULT_TOP_CAM.read_text(encoding="utf-8"))["camera"])
	spec = load_physics_spec()
	rng = np.random.default_rng(seed)
	q_park = normalized_to_rad(np.array(REST_U, dtype=np.float64))
	q_park[5] = 0.85

	n_half = n // 2
	labels = [True] * n_half + [False] * (n - n_half)
	rng.shuffle(labels)

	done = 0
	attempt = 0
	while done < n:
		attempt += 1
		sub_rng = np.random.default_rng(seed + attempt * 131)
		defective = labels[done]
		lay = sample_layout(sub_rng, top_cam, defective=defective)
		lay.defect_face = 4  # top face (+Z) in FACES order, cleanly visible to top camera
		lay.defect_kind = "cross_var" if defective else DEFECT_KINDS[0]
		lay.defect_seed = int(seed * 101 + attempt)
		lay.markers = []

		cell = Cell(lay, SO101_MJCF_DIR, physics=spec, dynamic_clutter=True, assisted_grasp=False, face_probes=True)
		try:
			cell.set_joints(q_park)
			cell.step(q_park)
			cell.step(q_park)
			vis = cell.face_visibility("top", crop=None, data=cell.data)
			if int(vis["brick"]) < 200 or (defective and int(vis["defect"]) < 25):
				continue
			bbox = _brick_bbox(cell, "top", None, cell.data)
			if bbox is None:
				continue
			mj_top = _render_rgb(cell, "top", cell.data).copy()
			mj2_top = _render_rgb(cell, "top", cell.data).copy()
			geoms, nodes = _scene_nodes(cell, mesh_dir)
			poses, cam_top = _geom_poses(cell, cell.data, geoms, "top")
			fovy = {"top": _camera_fovy(cell.model, cell.camera_id("top"))}
		finally:
			cell.close()

		meta = {
			"index": done,
			"attempt": attempt,
			"defective": bool(defective),
			"defect_px": int(vis["defect"]),
			"brick_px": int(vis["brick"]),
			"bbox": [int(v) for v in bbox],
			"nodes": nodes,
			"fovy": fovy,
		}
		np.savez_compressed(
			out_dir / f"cn_{done:04d}.npz",
			meta=json.dumps(meta),
			mj_top=mj_top[None, ...],
			mj2_top=mj2_top[None, ...],
			poses=poses[None, ...],
			cam_top=cam_top[None, ...],
		)
		done += 1
	print(f"[crossnet] recorded {done} layouts ({sum(labels)} defective, {n - sum(labels)} normal)", flush=True)


def _link_or_copy_act(run: Path, act_run: Path) -> None:
	src_states = sorted((act_run / "states").glob("*.npz"))
	if not src_states:
		raise FileNotFoundError(f"no ACT states found in {act_run / 'states'}")
	dst_states = run / "act" / "states"
	dst_states.mkdir(parents=True, exist_ok=True)
	for f in src_states:
		shutil.copy2(f, dst_states / f.name)
	mesh_dir = run / "meshes"
	mesh_dir.mkdir(parents=True, exist_ok=True)
	for mf in (act_run / "meshes").glob("*.npz"):
		if not (mesh_dir / mf.name).exists():
			shutil.copy2(mf, mesh_dir / mf.name)
	print(f"[act] copied {len(src_states)} val grasp layouts from {act_run}", flush=True)


def _record_smolvla(run: Path, starts_root: Path, n: int) -> None:
	from digital_twin_armigo.inspection.scorer import FixedScorer
	from digital_twin_armigo.vla.client_policy import extract_student_images
	from digital_twin_armigo.vla.sort_carry import restore_held_start

	out_dir = run / "smolvla" / "states"
	out_dir.mkdir(parents=True, exist_ok=True)
	mesh_dir = run / "meshes"
	scorer = FixedScorer(lambda cam, img: -1.0, {"top": 0.0, "wrist_cam": 0.0})

	case_dirs = sorted(p for p in starts_root.glob("case-*") if p.is_dir())[:n]
	if len(case_dirs) < n:
		raise FileNotFoundError(f"expected {n} cases under {starts_root}, found {len(case_dirs)}")

	for idx, cdir in enumerate(case_dirs):
		tdir = run / "_tmp_trace" / cdir.name
		if tdir.exists():
			shutil.rmtree(tdir)
		twin, start_meta = restore_held_start(cdir, scorer, tdir, video=False)
		try:
			cell = twin.cell
			obs_now = twin._observe()
			imgs1 = extract_student_images(twin.record._render(cell))
			mj_top_full = cell.rgb("top").copy()
			mj_wrist = cell.rgb("wrist_cam").copy()
			mj2_top_full = cell.rgb("top").copy()
			mj2_wrist = cell.rgb("wrist_cam").copy()
			geoms, nodes = _scene_nodes(cell, mesh_dir)
			poses, cam_top = _geom_poses(cell, cell.data, geoms, "top")
			_, cam_wrist = _geom_poses(cell, cell.data, geoms, "wrist_cam")
			fovy = {
				"top": _camera_fovy(cell.model, cell.camera_id("top")),
				"wrist": _camera_fovy(cell.model, cell.camera_id("wrist_cam")),
			}
		finally:
			twin.close()
			shutil.rmtree(tdir, ignore_errors=True)

		meta = {
			"case_dir": cdir.name,
			"case": start_meta["case"],
			"stratum": start_meta["stratum"],
			"q_t": [float(v) for v in obs_now["q"]],
			"q_prev": [float(v) for v in start_meta["q_prev"]],
			"prev_action": [float(v) for v in start_meta["prev_action"]],
			"gripper_cmd": float(obs_now["gripper_cmd"]),
			"nodes": nodes,
			"fovy": fovy,
		}
		np.savez_compressed(
			out_dir / f"sv_{idx:04d}_{cdir.name}.npz",
			meta=json.dumps(meta),
			mj_top=mj_top_full[None, ...],
			mj_wrist=mj_wrist[None, ...],
			mj2_top=mj2_top_full[None, ...],
			mj2_wrist=mj2_wrist[None, ...],
			depth=imgs1["top_depth_v2"][None, ...],
			poses=poses[None, ...],
			cam_top=cam_top[None, ...],
			cam_wrist=cam_wrist[None, ...],
		)
	shutil.rmtree(run / "_tmp_trace", ignore_errors=True)
	print(f"[smolvla] recorded {len(case_dirs)} confirm400 held-brick starts", flush=True)


def cmd_record(a) -> None:
	a.run.mkdir(parents=True, exist_ok=True)
	_record_crossnet(a.run, n=a.n_crossnet, seed=a.seed)
	_link_or_copy_act(a.run, a.act_run)
	_record_smolvla(a.run, a.starts, n=a.n_smolvla)


# -------------------------------------------------------------------------------------- render (Isaac)


def cmd_render(a) -> None:
	os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
	from isaacsim import SimulationApp

	renderer_name = "RaytracedLighting" if a.mode == "isaac_rt" else "PathTracing"
	app = SimulationApp({"headless": True, "renderer": renderer_name, "width": WIDTH, "height": HEIGHT})
	failed = False
	try:
		import carb
		import omni.replicator.core as rep
		import omni.usd
		from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, Vt

		settings = carb.settings.get_settings()
		settings.set("/rtx/rendermode", renderer_name)
		if a.mode == "isaac_rtx":
			settings.set("/rtx/pathtracing/spp", 32)
			settings.set("/rtx/pathtracing/totalSpp", a.spp)
			rt_subframes = max(1, a.spp // 32)
		else:
			rt_subframes = 1
		settings.set("/omni/replicator/captureOnPlay", False)
		rep.orchestrator.set_capture_on_play(False)

		mesh_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
		t_start = time.perf_counter()

		for suite in ("crossnet", "act", "smolvla"):
			files = sorted((a.run / suite / "states").glob("*.npz"))
			out_dir = a.run / suite / a.mode
			out_dir.mkdir(parents=True, exist_ok=True)
			files = [f for f in files if not (out_dir / f.name).exists()]
			if not files:
				continue
			for f in files:
				with np.load(f, allow_pickle=False) as z:
					meta = json.loads(str(z["meta"]))
					poses = z["poses"]
					cams = {"top": z["cam_top"]}
					if "cam_wrist" in z.files:
						cams["wrist"] = z["cam_wrist"]
				nodes = meta["nodes"]
				omni.usd.get_context().new_stage()
				stage = omni.usd.get_context().get_stage()
				UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
				UsdGeom.SetStageMetersPerUnit(stage, 1)
				xforms = []
				for node in nodes:
					path = "/World/" + node["id"]
					kind, size = node["type"], node["size"]
					xform = UsdGeom.Xform.Define(stage, path)
					xform.AddTranslateOp()
					xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
					xform.AddScaleOp()
					scale = [1.0, 1.0, 1.0]
					if kind == "mesh":
						if node["mesh"] not in mesh_cache:
							with np.load(a.run / "meshes" / f"{node['mesh']}.npz") as m:
								mesh_cache[node["mesh"]] = (m["vertices"], m["faces"])
						verts, faces = mesh_cache[node["mesh"]]
						shape = UsdGeom.Mesh.Define(stage, path + "/Shape")
						shape.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(verts))
						shape.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)))
						shape.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.reshape(-1)))
						shape.CreateSubdivisionSchemeAttr("none")
						shape.CreateDoubleSidedAttr(True)
					elif kind in ("box", "plane"):
						shape = UsdGeom.Cube.Define(stage, path + "/Shape")
						shape.CreateSizeAttr(2)
						if kind == "box":
							scale = size[:3]
						else:
							UsdGeom.Xformable(shape).AddTranslateOp().Set(Gf.Vec3d(0, 0, -1))
							scale = [max(size[0], 2), max(size[1], 2), 0.0005]
					elif kind == "cylinder":
						shape = UsdGeom.Cylinder.Define(stage, path + "/Shape")
						shape.CreateRadiusAttr(size[0])
						shape.CreateHeightAttr(2 * size[1])
						shape.CreateAxisAttr("Z")
					elif kind == "capsule":
						shape = UsdGeom.Capsule.Define(stage, path + "/Shape")
						shape.CreateRadiusAttr(size[0])
						shape.CreateHeightAttr(2 * size[1])
						shape.CreateAxisAttr("Z")
					elif kind == "sphere":
						shape = UsdGeom.Sphere.Define(stage, path + "/Shape")
						shape.CreateRadiusAttr(size[0])
					elif kind == "ellipsoid":
						shape = UsdGeom.Sphere.Define(stage, path + "/Shape")
						shape.CreateRadiusAttr(1.0)
						scale = size[:3]
					else:
						raise ValueError(f"unsupported geometry {kind}")
					xform.GetOrderedXformOps()[2].Set(Gf.Vec3d(*scale))
					material = UsdShade.Material.Define(stage, path + "/Material")
					shader = UsdShade.Shader.Define(stage, path + "/Material/Shader")
					shader.CreateIdAttr("UsdPreviewSurface")
					shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*node["color"][:3]))
					shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(
						0.32 if node["name"].startswith(("brick", "defect")) else 0.48
					)
					material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
					UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(material)
					xforms.append(xform.GetOrderedXformOps())

				UsdLux.DomeLight.Define(stage, "/World/Dome").CreateIntensityAttr(a.dome)
				key = UsdLux.RectLight.Define(stage, "/World/Key")
				key.CreateIntensityAttr(a.key)
				key.CreateWidthAttr(1.2)
				key.CreateHeightAttr(1.2)
				UsdGeom.Xformable(key).AddTranslateOp().Set(Gf.Vec3d(0.2, -0.3, 1.5))

				cam_ops, annots = {}, {}
				for name in cams:
					cam = UsdGeom.Camera.Define(stage, f"/World/Cam_{name}")
					cam.CreateFocalLengthAttr(20.955)
					cam.CreateClippingRangeAttr(Gf.Vec2f(0.005, 100))
					fovy_val = meta["fovy"][name] if name in meta["fovy"] else meta["fovy"]["wrist_cam"]
					vert_ap = float(2 * 20.955 * np.tan(np.deg2rad(fovy_val) / 2))
					cam.CreateVerticalApertureAttr(vert_ap)
					cam.CreateHorizontalApertureAttr(vert_ap * WIDTH / HEIGHT)
					cxf = UsdGeom.Xformable(cam)
					cxf.AddTranslateOp()
					cxf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
					cam_ops[name] = cxf.GetOrderedXformOps()
					product = rep.create.render_product(str(cam.GetPath()), (WIDTH, HEIGHT))
					annots[name] = rep.AnnotatorRegistry.get_annotator("rgb")
					annots[name].attach(product)

				for _ in range(8):
					app.update()
				out: dict[str, list[np.ndarray]] = {name: [] for name in cams}
				for i in range(len(poses)):
					for op, p in zip(xforms, poses[i], strict=True):
						op[0].Set(Gf.Vec3d(*p[:3]))
						op[1].Set(Gf.Quatd(float(p[6]), Gf.Vec3d(*p[3:6])))
					for name, ops in cam_ops.items():
						cp = cams[name][i]
						ops[0].Set(Gf.Vec3d(*cp[:3]))
						ops[1].Set(Gf.Quatd(float(cp[6]), Gf.Vec3d(*cp[3:6])))
					for _ in range(a.flush_steps):
						app.update()
					for _attempt in range(6):
						rep.orchestrator.step(rt_subframes=rt_subframes, delta_time=0.0)
						got = {name: np.asarray(annots[name].get_data()) for name in out}
						if all(g_.ndim == 3 for g_ in got.values()):
							break
					else:
						raise RuntimeError(f"{suite}/{f.stem} frame {i}: annotator returned no image")
					for name, frames in out.items():
						frames.append(np.ascontiguousarray(got[name][:, :, :3], dtype=np.uint8))
				np.savez_compressed(out_dir / f.name, **{k: np.stack(v) for k, v in out.items()})
			print(f"[{a.mode}] rendered {suite}: {len(files)} files ({time.perf_counter() - t_start:.1f}s)", flush=True)
	except BaseException:
		import traceback

		traceback.print_exc()
		sys.stderr.flush()
		failed = True
	finally:
		if failed:
			os._exit(1)
		app.close()


# -------------------------------------------------------------------------------------- predict


def _predict_crossnet(run: Path, spec_path: Path) -> None:
	from digital_twin_armigo.inspection.scorer import default_sup_scorer

	pred_dir = run / "crossnet" / "pred"
	pred_dir.mkdir(parents=True, exist_ok=True)
	files = sorted((run / "crossnet" / "states").glob("*.npz"))
	renderers = ("mj", "mj2", "isaac_rt", "isaac_rtx")

	with default_sup_scorer(spec_path) as scorer:
		for f in files:
			with np.load(f, allow_pickle=False) as z:
				meta = json.loads(str(z["meta"]))
				mj_top, mj2_top = z["mj_top"][0], z["mj2_top"][0]
			bbox = tuple(meta["bbox"])
			imgs = {"mj": mj_top, "mj2": mj2_top}
			for rname in ("isaac_rt", "isaac_rtx"):
				with np.load(run / "crossnet" / rname / f.name) as rz:
					imgs[rname] = rz["top"][0]
			scores = {}
			heads = {}
			for rname in renderers:
				crop = square_crop(imgs[rname], bbox, CROP_PAD, CROP_SIZE, clamp=False)
				sc, hd = scorer.score_with_details("top", crop)
				scores[rname] = float(sc)
				heads[rname] = hd
			row = {
				"index": meta["index"],
				"defective": meta["defective"],
				"defect_px": meta["defect_px"],
				"scores": scores,
				"heads": heads,
			}
			(pred_dir / f"{f.stem}.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
	print(f"[crossnet] scored {len(files)} layouts across {renderers}", flush=True)


def _predict_act(run: Path, ckpt: Path, device: str) -> None:
	from types import SimpleNamespace

	from digital_twin_armigo.vla.client_policy import ChunkClientPolicy
	from digital_twin_armigo.vla.server import LocalChunkPredictor

	predictor = LocalChunkPredictor.from_checkpoint(ckpt, device=device)
	client = ChunkClientPolicy(predictor, mode="sync")
	pred_dir = run / "act" / "pred"
	pred_dir.mkdir(parents=True, exist_ok=True)
	renderers = ("mj", "mj2", "isaac_rt", "isaac_rtx")

	try:
		for f in sorted((run / "act" / "states").glob("*.npz")):
			with np.load(f, allow_pickle=False) as z:
				meta = json.loads(str(z["meta"]))
				z_d = {k: z[k] for k in z.files}
			extra = {}
			for rname in ("isaac_rt", "isaac_rtx"):
				with np.load(run / "act" / rname / f.name) as rz:
					extra[rname] = {k: rz[k] for k in rz.files}
			out: dict[str, list] = {}
			for i in range(len(z_d["segment_frame"])):
				for rname in renderers:
					if rname in ("mj", "mj2"):
						top_rgb, wrist_rgb = z_d[f"{rname}_top"][i], z_d[f"{rname}_wrist"][i]
					else:
						top_rgb, wrist_rgb = extra[rname]["top"][i], extra[rname]["wrist"][i]
					imgs = {"top_rgb": top_rgb, "wrist": wrist_rgb, "top_depth": z_d["depth"][i]}
					obs = SimpleNamespace(
						task=meta["task"],
						images=lambda imgs=imgs: imgs,
						q=z_d["q"][i],
						q_prev=z_d["q_prev"][i],
						prev_action=z_d["prev_action"][i],
						gripper_cmd=float(z_d["gripper_cmd"][i]),
						segment_frame=int(z_d["segment_frame"][i]),
					)
					res = predictor.predict(client._build_payload(obs))
					out.setdefault(f"{rname}_actions", []).append(np.asarray(res["actions"], dtype=np.float64))
					out.setdefault(f"{rname}_probs", []).append(np.asarray(res["end_step_probs"], dtype=np.float64))
			np.savez_compressed(pred_dir / f.name, **{k: np.stack(v) for k, v in out.items()})
		print(
			f"[act] predicted {len(list((run / 'act' / 'states').glob('*.npz')))} layouts across {renderers}",
			flush=True,
		)
	finally:
		client.close()


def _predict_smolvla(run: Path, ckpt: Path, actor_path: Path, device: str) -> None:
	import torch

	from digital_twin_armigo.vla.contract import ACTION_DIM, STATE_DIM, STUDENT_INPUT_CONTRACT_V3, encode_student_state
	from digital_twin_armigo.vla.dsrl import NumpyLatentActor, low_dim_obs
	from digital_twin_armigo.vla.models import SmolVLAWithEndHead
	from digital_twin_armigo.vla.server import validate_predict_payload

	model = SmolVLAWithEndHead.load_checkpoint(ckpt, device=device, local_files_only=True)
	model.eval_precision = "bf16"
	actor = NumpyLatentActor(actor_path, mode="det")
	horizon = int(model.horizon)
	max_action_dim = int(model.policy.config.max_action_dim)
	expected_shapes = {
		"observation.images.top_rgb_v2": (3, 416, 512),
		"observation.images.top_depth_v2": (3, 416, 512),
		"observation.images.wrist": (3, 480, 640),
	}

	pred_dir = run / "smolvla" / "pred"
	pred_dir.mkdir(parents=True, exist_ok=True)
	renderers = ("mj", "mj2", "isaac_rt", "isaac_rtx")
	x0, y0, w_c, h_c = TOP_CROP

	files = sorted((run / "smolvla" / "states").glob("*.npz"))
	for idx, f in enumerate(files):
		with np.load(f, allow_pickle=False) as z:
			meta = json.loads(str(z["meta"]))
			depth = z["depth"][0]
			mj_top, mj_wrist = z["mj_top"][0], z["mj_wrist"][0]
			mj2_top, mj2_wrist = z["mj2_top"][0], z["mj2_wrist"][0]
		imgs_by_r = {"mj": (mj_top, mj_wrist), "mj2": (mj2_top, mj2_wrist)}
		for rname in ("isaac_rt", "isaac_rtx"):
			with np.load(run / "smolvla" / rname / f.name) as rz:
				imgs_by_r[rname] = (rz["top"][0], rz["wrist"][0])

		out: dict[str, Any] = {}
		for plate_idx, plate in enumerate(("green", "pink")):
			task = {
				"kind": "carry_to_bowl",
				"instruction": f"Move the held brick above the {plate} plate and hold it there.",
				"bowl": None,
				"view": None,
				"views": None,
				"roll_deg": None,
			}
			q_t = np.asarray(meta["q_t"], dtype=np.float32)
			q_prev = np.asarray(meta["q_prev"], dtype=np.float32)
			prev_act = np.asarray(meta["prev_action"], dtype=np.float32)
			g_cmd = float(meta["gripper_cmd"])
			state_vec = encode_student_state(
				q_t=q_t,
				q_prev=q_prev,
				prev_action=prev_act,
				gripper_cmd=g_cmd,
				task=task,
				segment_frame=0,
				input_contract=STUDENT_INPUT_CONTRACT_V3,
			)
			assert state_vec.shape == (STATE_DIM,)

			seed = 1000 + idx * 2 + plate_idx
			g_cpu = torch.Generator(device="cpu").manual_seed(seed)
			base_noise = torch.randn((1, horizon, max_action_dim), generator=g_cpu, dtype=torch.float32)
			low = low_dim_obs(q_t, q_prev, prev_act, g_cmd, 0, plate)

			for rname in renderers:
				top_full, wrist_full = imgs_by_r[rname]
				top_crop = np.ascontiguousarray(top_full[y0 : y0 + h_c, x0 : x0 + w_c])
				payload = {
					"top_rgb_v2": top_crop,
					"top_depth_v2": depth,
					"wrist": wrist_full,
					"q_t": q_t,
					"q_prev": q_prev,
					"prev_action": prev_act,
					"gripper_cmd": g_cmd,
					"task": task,
					"segment_frame": 0,
				}
				prep = validate_predict_payload(
					payload,
					expected_shapes=expected_shapes,
					zero_bowl=True,
					input_contract=STUDENT_INPUT_CONTRACT_V3,
					uint8_images=True,
				)
				with torch.inference_mode():
					batch: dict[str, Any] = {
						k: torch.from_numpy(arr).to(device=device, non_blocking=True).float().div_(255.0).unsqueeze(0)
						for k, arr in prep["images"].items()
					}
					batch["observation.state"] = torch.from_numpy(prep["state"]).to(device=device).unsqueeze(0)
					batch["task"] = [prep["task"]]

					act_p1, probs_p1 = model.predict_chunk(batch, noise=base_noise.clone())
					pooled = model.last_pooled_prefix[0].detach().float().cpu().numpy()

					w = actor.act(pooled, low)
					dsrl_noise = base_noise.clone()
					dsrl_noise[0, :, :ACTION_DIM] = torch.from_numpy(w)
					act_dsrl, probs_dsrl = model.predict_chunk(batch, noise=dsrl_noise)

				key_prefix = f"{plate}_{rname}"
				out[f"{key_prefix}_p1_actions"] = act_p1[0].detach().cpu().numpy().astype(np.float64)
				out[f"{key_prefix}_p1_probs"] = probs_p1[0].detach().cpu().numpy().astype(np.float64)
				out[f"{key_prefix}_dsrl_actions"] = act_dsrl[0].detach().cpu().numpy().astype(np.float64)
				out[f"{key_prefix}_dsrl_probs"] = probs_dsrl[0].detach().cpu().numpy().astype(np.float64)
		np.savez_compressed(pred_dir / f.name, **out)
	print(f"[smolvla] predicted {len(files)} layouts × 2 instructions across {renderers}", flush=True)


def cmd_predict(a) -> None:
	if a.model == "crossnet":
		_predict_crossnet(a.run, a.crossnet_spec)
	elif a.model == "act":
		_predict_act(a.run, a.act_ckpt, a.device)
	elif a.model == "smolvla":
		_predict_smolvla(a.run, a.smolvla_ckpt, a.dsrl_actor, a.device)


# -------------------------------------------------------------------------------------- report + figure


def _edge_alignment(mj: np.ndarray, rt: np.ndarray) -> float:
	import cv2

	e1 = cv2.Canny(cv2.cvtColor(mj, cv2.COLOR_RGB2GRAY), 40, 120) > 0
	e2 = cv2.Canny(cv2.cvtColor(rt, cv2.COLOR_RGB2GRAY), 40, 120) > 0
	e2 = cv2.dilate(e2.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
	return float((e1 & e2).sum() / max(int(e1.sum()), 1))


def _auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
	pos = y_score[y_true]
	neg = y_score[~y_true]
	wins = 0.0
	for p in pos:
		wins += float((p > neg).sum()) + 0.5 * float((p == neg).sum())
	return float(wins / (len(pos) * len(neg)))


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
	rx = np.argsort(np.argsort(x)).astype(np.float64)
	ry = np.argsort(np.argsort(y)).astype(np.float64)
	rx -= rx.mean()
	ry -= ry.mean()
	return float((rx @ ry) / (np.linalg.norm(rx) * np.linalg.norm(ry) + 1e-12))


def _render_comparison_figure(run: Path, fig_path: Path) -> str:
	import cv2

	files = sorted((run / "smolvla" / "states").glob("*.npz"))
	f = files[0]
	with np.load(f, allow_pickle=False) as z:
		mj_top, mj_wrist = z["mj_top"][0], z["mj_wrist"][0]
	with np.load(run / "smolvla" / "isaac_rt" / f.name) as z:
		rt_top, rt_wrist = z["top"][0], z["wrist"][0]
	with np.load(run / "smolvla" / "isaac_rtx" / f.name) as z:
		rtx_top, rtx_wrist = z["top"][0], z["wrist"][0]

	x0, y0, w_c, h_c = TOP_CROP
	cols = [
		("MuJoCo", mj_top[y0 : y0 + h_c, x0 : x0 + w_c], mj_wrist),
		("Isaac (Real-Time)", rt_top[y0 : y0 + h_c, x0 : x0 + w_c], rt_wrist),
		("Isaac + RTX (PathTracing)", rtx_top[y0 : y0 + h_c, x0 : x0 + w_c], rtx_wrist),
	]

	tile_w, top_h, wrist_h = 440, 358, 330
	header_h, gap, pad = 42, 10, 14
	W = pad * 2 + tile_w * 3 + gap * 2
	H = pad * 2 + header_h + top_h + gap + wrist_h
	canvas = np.full((H, W, 3), 22, dtype=np.uint8)

	for ci, (label, top_img, wrist_img) in enumerate(cols):
		x = pad + ci * (tile_w + gap)
		cv2.rectangle(canvas, (x, pad), (x + tile_w, pad + header_h - 6), (34, 38, 44), -1)
		cv2.putText(
			canvas,
			label,
			(x + 12, pad + 24),
			cv2.FONT_HERSHEY_SIMPLEX,
			0.62,
			(238, 241, 245),
			1,
			cv2.LINE_AA,
		)
		top_res = cv2.resize(top_img, (tile_w, top_h), interpolation=cv2.INTER_AREA)
		wrist_res = cv2.resize(wrist_img, (tile_w, wrist_h), interpolation=cv2.INTER_AREA)
		y_top = pad + header_h
		y_w = y_top + top_h + gap
		canvas[y_top : y_top + top_h, x : x + tile_w] = top_res
		canvas[y_w : y_w + wrist_h, x : x + tile_w] = wrist_res
		cv2.putText(
			canvas, "top", (x + 10, y_top + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 2, cv2.LINE_AA
		)
		cv2.putText(canvas, "top", (x + 10, y_top + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)
		cv2.putText(
			canvas, "wrist", (x + 10, y_w + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 2, cv2.LINE_AA
		)
		cv2.putText(canvas, "wrist", (x + 10, y_w + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)

	fig_path.parent.mkdir(parents=True, exist_ok=True)
	cv2.imwrite(str(fig_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
	return f.stem


def cmd_report(a) -> None:
	renderers = ("mj", "mj2", "isaac_rt", "isaac_rtx")

	# 1. CrossNet report
	cn_rows = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((a.run / "crossnet" / "pred").glob("*.json"))]
	y_true = np.array([r["defective"] for r in cn_rows], dtype=bool)
	cn_summary: dict[str, Any] = {"n_layouts": len(cn_rows), "n_defective": int(y_true.sum()), "renderers": {}}
	s_mj = np.array([r["scores"]["mj"] for r in cn_rows], dtype=np.float64)
	for rname in renderers:
		s = np.array([r["scores"][rname] for r in cn_rows], dtype=np.float64)
		acc_default = float((((s > 0.0) == y_true).mean()))
		thr_local = max(0.0, float(np.quantile(s[~y_true], 0.95)))
		acc_local = float((((s > thr_local) == y_true).mean()))
		cn_summary["renderers"][rname] = {
			"auroc": round(_auroc(y_true, s), 4),
			"spearman_vs_mj": round(_spearman(s_mj, s), 4),
			"mean_abs_delta_score_vs_mj": round(float(np.abs(s - s_mj).mean()), 4),
			"acc_default_thr": round(acc_default, 4),
			"acc_local_calibrated": round(acc_local, 4),
			"local_thr": round(thr_local, 4),
		}

	# 2. ACT report (same anchor definition as act_rtx_zeroshot.py: seg_frame <= 89)
	act_summary: dict[str, Any] = {"n_layouts": 0, "n_anchors": 0, "renderers": {}}
	act_by_r: dict[str, list[dict[str, float]]] = {r: [] for r in renderers}
	act_files = sorted((a.run / "act" / "pred").glob("*.npz"))
	for pf in act_files:
		with np.load(a.run / "act" / "states" / pf.name, allow_pickle=False) as sz, np.load(pf) as pz:
			meta = json.loads(str(sz["meta"]))
			sfs = sz["segment_frame"]
			T = np.asarray(meta["teacher_actions"], dtype=np.float64)
			L = len(T)
			for i, sf in enumerate(sfs):
				if int(sf) > 89:
					continue
				P_mj = pz["mj_actions"][i]
				H = P_mj.shape[0]
				n_step = min(H, L - int(sf))
				true_k = (L - int(sf)) if (L - int(sf)) <= H else H + 1
				for rname in renderers:
					P = pz[f"{rname}_actions"][i]
					probs = pz[f"{rname}_probs"][i]
					act_by_r[rname].append(
						{
							"d_mj_j02_mrad": float(1000.0 * np.abs(P[:n_step, :3] - P_mj[:n_step, :3]).mean()),
							"d_mj_all6_mrad": float(1000.0 * np.abs(P[:n_step, :6] - P_mj[:n_step, :6]).mean()),
							"teacher_chunk_j02_mrad": float(
								1000.0 * np.abs(P[:n_step, :3] - T[int(sf) : int(sf) + n_step, :3]).mean()
							),
							"k_err": float(abs(int(np.argmax(probs)) - true_k)),
						}
					)
	act_summary["n_layouts"] = len(act_files)
	act_summary["n_anchors"] = len(act_by_r["mj"])
	mj_teacher_err = float(np.mean([x["teacher_chunk_j02_mrad"] for x in act_by_r["mj"]]))
	for rname in renderers:
		rows = act_by_r[rname]
		t_err = float(np.mean([x["teacher_chunk_j02_mrad"] for x in rows]))
		act_summary["renderers"][rname] = {
			"delta_vs_mj_j02_mrad": round(float(np.mean([x["d_mj_j02_mrad"] for x in rows])), 3),
			"delta_vs_mj_all6_mrad": round(float(np.mean([x["d_mj_all6_mrad"] for x in rows])), 3),
			"delta_vs_mj_j02_deg": round(float(np.degrees(np.mean([x["d_mj_j02_mrad"] for x in rows]) / 1000.0)), 3),
			"teacher_chunk_j02_mrad": round(t_err, 3),
			"teacher_err_delta_mrad": round(t_err - mj_teacher_err, 3),
			"end_step_mae_frames": round(float(np.mean([x["k_err"] for x in rows])), 2),
		}

	# 3. SmolVLA report (P1 and P1 + DSRL, 16 layouts × 2 instructions = 32 queries)
	sv_files = sorted((a.run / "smolvla" / "pred").glob("*.npz"))
	sv_summary: dict[str, Any] = {"n_layouts": len(sv_files), "n_queries": 2 * len(sv_files), "p1": {}, "dsrl": {}}
	for arm in ("p1", "dsrl"):
		instr_swaps = []
		for pf in sv_files:
			with np.load(pf) as pz:
				a_g = pz[f"green_mj_{arm}_actions"]
				a_p = pz[f"pink_mj_{arm}_actions"]
				instr_swaps.append(float(1000.0 * np.abs(a_g[:, :5] - a_p[:, :5]).mean()))
		sv_summary[f"{arm}_instruction_swap_signal_j04_mrad"] = round(float(np.mean(instr_swaps)), 2)

		for rname in renderers:
			d_chunk_j04, d_a0_j04, d_all6, d_k = [], [], [], []
			for pf in sv_files:
				with np.load(pf) as pz:
					for plate in ("green", "pink"):
						A_mj = pz[f"{plate}_mj_{arm}_actions"]
						P_mj = pz[f"{plate}_mj_{arm}_probs"]
						A = pz[f"{plate}_{rname}_{arm}_actions"]
						P = pz[f"{plate}_{rname}_{arm}_probs"]
						d_chunk_j04.append(float(1000.0 * np.abs(A[:, :5] - A_mj[:, :5]).mean()))
						d_a0_j04.append(float(1000.0 * np.abs(A[0, :5] - A_mj[0, :5]).mean()))
						d_all6.append(float(1000.0 * np.abs(A[:, :6] - A_mj[:, :6]).mean()))
						d_k.append(float(abs(int(np.argmax(P)) - int(np.argmax(P_mj)))))
			mean_mrad = float(np.mean(d_chunk_j04))
			sv_summary[arm][rname] = {
				"delta_vs_mj_chunk_j04_mrad": round(mean_mrad, 3),
				"delta_vs_mj_chunk_j04_deg": round(float(np.degrees(mean_mrad / 1000.0)), 3),
				"delta_vs_mj_a0_j04_mrad": round(float(np.mean(d_a0_j04)), 3),
				"delta_vs_mj_chunk_all6_mrad": round(float(np.mean(d_all6)), 3),
				"end_step_shift_frames": round(float(np.mean(d_k)), 3),
			}

	# 4. Brightness & edge-alignment quality check on SmolVLA & CrossNet
	qual: dict[str, Any] = {}
	for suite in ("crossnet", "smolvla"):
		files = sorted((a.run / suite / "states").glob("*.npz"))
		q_s: dict[str, Any] = {}
		for rname in ("mj", "isaac_rt", "isaac_rtx"):
			meds, aligns = [], []
			for f in files:
				with np.load(f, allow_pickle=False) as sz:
					mj_top = sz["mj_top"][0]
				if rname == "mj":
					img = mj_top
				else:
					with np.load(a.run / suite / rname / f.name) as rz:
						img = rz["top"][0]
				meds.append(float(np.median(img)))
				aligns.append(_edge_alignment(mj_top, img))
			q_s[rname] = {
				"median_rgb": round(float(np.mean(meds)), 1),
				"edge_align_within_2px": round(float(np.mean(aligns)), 3),
			}
		qual[suite] = q_s

	fig_stem = _render_comparison_figure(a.run, a.figure)
	summary = {
		"renderers": ["MuJoCo", "Isaac Real-Time (RayTracedLighting)", "Isaac + RTX (PathTracing 64 spp)"],
		"crossnet": cn_summary,
		"act": act_summary,
		"smolvla": sv_summary,
		"render_quality": qual,
		"comparison_figure": str(a.figure),
		"comparison_case": fig_stem,
	}
	a.out.mkdir(parents=True, exist_ok=True)
	(a.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

	lines = [
		"# Controlled 3-Renderer × 3-Neural-Network Comparison (2026-12-18)",
		"",
		"Identical simulator states, camera poses, depth, proprioception, instructions and noise seeds rendered with:",
		"1. `mj`: MuJoCo rasterizer",
		"2. `isaac_rt`: Isaac Sim Real-Time (`RayTracedLighting`)",
		"3. `isaac_rtx`: Isaac Sim Path Tracing (`PathTracing`, 64 spp)",
		"(`mj2`: second MuJoCo render of identical state as shadow-noise floor.)",
		"",
		"## 1. CrossNet defect detector (32 held-out layouts, 16 defective / 16 normal)",
		"",
		"| Renderer | AUROC | Spearman ρ vs MJ | Mean |Δscore| vs MJ | Default acc | Local-thr acc |",
		"|---|---:|---:|---:|---:|---:|",
	]
	for rname in renderers:
		d = cn_summary["renderers"][rname]
		lines.append(
			f"| `{rname}` | {d['auroc']:.4f} | {d['spearman_vs_mj']:.4f} | {d['mean_abs_delta_score_vs_mj']:.4f} | "
			f"{d['acc_default_thr']:.4f} | {d['acc_local_calibrated']:.4f} |"
		)
	lines += [
		"",
		"## 2. ACT grasp policy (16 val layouts × 10 anchors = 160 states)",
		"",
		"| Renderer | |Δa| vs MJ (j0–j2, mrad) | |Δa| vs MJ (deg) | Teacher chunk MAE (mrad) | Δ Teacher MAE | End-step MAE (frames) |",
		"|---|---:|---:|---:|---:|---:|",
	]
	for rname in renderers:
		d = act_summary["renderers"][rname]
		lines.append(
			f"| `{rname}` | {d['delta_vs_mj_j02_mrad']:.2f} | {d['delta_vs_mj_j02_deg']:.3f}° | "
			f"{d['teacher_chunk_j02_mrad']:.2f} | {d['teacher_err_delta_mrad']:+.2f} | {d['end_step_mae_frames']:.2f} |"
		)
	lines += [
		"",
		f"## 3. SmolVLA P1 + DSRL (16 confirm400 starts × 2 instructions = 32 queries; instruction-swap signal |green − pink| on MJ = {sv_summary['dsrl_instruction_swap_signal_j04_mrad']:.1f} mrad)",
		"",
		"| Variant / Renderer | |Δa| vs MJ (j0–j4, mrad) | |Δa| vs MJ (deg) | Step-0 |Δa₀| (mrad) | End-step shift (frames) |",
		"|---|---:|---:|---:|---:|",
	]
	for arm in ("p1", "dsrl"):
		for rname in renderers:
			d = sv_summary[arm][rname]
			lines.append(
				f"| `{arm}/{rname}` | {d['delta_vs_mj_chunk_j04_mrad']:.2f} | {d['delta_vs_mj_chunk_j04_deg']:.3f}° | "
				f"{d['delta_vs_mj_a0_j04_mrad']:.2f} | {d['end_step_shift_frames']:.3f} |"
			)
	lines += ["", "## 4. Render quality check", "", json.dumps(qual, indent=2), ""]
	(a.out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
	print("\n".join(lines))


def main(argv: list[str] | None = None) -> int:
	p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	sub = p.add_subparsers(dest="cmd", required=True)

	r = sub.add_parser("record")
	r.add_argument("--run", type=Path, required=True)
	r.add_argument("--act-run", type=Path, default=DEFAULT_ACT_RUN)
	r.add_argument("--starts", type=Path, default=DEFAULT_CONFIRM_STARTS)
	r.add_argument("--n-crossnet", type=int, default=32)
	r.add_argument("--n-smolvla", type=int, default=16)
	r.add_argument("--seed", type=int, default=910000)

	d = sub.add_parser("render")
	d.add_argument("--run", type=Path, required=True)
	d.add_argument("--mode", choices=("isaac_rt", "isaac_rtx"), required=True)
	d.add_argument("--spp", type=int, default=64)
	d.add_argument("--dome", type=float, default=195.0)
	d.add_argument("--key", type=float, default=1050.0)
	d.add_argument("--flush-steps", type=int, default=2)

	q = sub.add_parser("predict")
	q.add_argument("--run", type=Path, required=True)
	q.add_argument("--model", choices=("crossnet", "act", "smolvla"), required=True)
	q.add_argument("--device", default="cuda")
	q.add_argument("--crossnet-spec", type=Path, default=DEFAULT_CROSSNET_SPEC)
	q.add_argument("--act-ckpt", type=Path, default=DEFAULT_ACT_CKPT)
	q.add_argument("--smolvla-ckpt", type=Path, default=DEFAULT_SMOLVLA_CKPT)
	q.add_argument("--dsrl-actor", type=Path, default=DEFAULT_DSRL_ACTOR)

	t = sub.add_parser("report")
	t.add_argument("--run", type=Path, required=True)
	t.add_argument("--out", type=Path, default=ROOT / "results/three-renderer-eval-2026-12-18")
	t.add_argument("--figure", type=Path, default=ROOT / "showcase/media/three_renderer_compare.png")

	a = p.parse_args(argv)
	{"record": cmd_record, "render": cmd_render, "predict": cmd_predict, "report": cmd_report}[a.cmd](a)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
