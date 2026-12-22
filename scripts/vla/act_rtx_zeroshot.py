"""Zero-shot renderer check: does the frozen ACT student's grasp output move when its RGB comes from Isaac RTX?

Identical simulator states, two renderers. The teacher (expert) trace of a val layout is replayed bitwise in MuJoCo
(:class:`ReplayPolicy`, the detector replaced by the recorded scores) up to the end of its FIRST ``grasp`` segment. At
anchor frames of that segment the script keeps what ``ChunkClientPolicy._build_payload`` would send (top RGB full
frame, wrist RGB, top depth, joint state, task) plus, for the same state:

- ``mj2``: a second MuJoCo render (shadow-edge noise: about +-1 level on a few dozen pixels), the noise baseline;
- ``mjflat``: a MuJoCo render with every texture replaced by its mean colour, which is what the Isaac replay does
  with materials (separates "flat materials" from "path-traced lighting");
- the world poses of every rendered geom and of both cameras, for the Isaac replay.

Isaac then path traces the full top (640x480, cropped like the client) and wrist (640x480) frames of those poses.
Depth, state and task stay MuJoCo. The frozen checkpoint predicts on every variant; the report compares j0-j2 errors
against the teacher, the change against the MuJoCo prediction, gripper and end-step outputs.

Four stages, three Pythons:

	.venv/Scripts/python scripts/vla/act_rtx_zeroshot.py record --run <scratch>/act-rtx-zeroshot/run-01 --n 16
	<isaac python> scripts/vla/act_rtx_zeroshot.py render --run <scratch>/act-rtx-zeroshot/run-01
	<lerobot python> scripts/vla/act_rtx_zeroshot.py predict --run ... --ckpt <scratch>/s11v2-fit30k/best
	.venv/Scripts/python scripts/vla/act_rtx_zeroshot.py report --run <scratch>/act-rtx-zeroshot/run-01
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts", ROOT / "scripts" / "anomaly"):
	if str(p) not in sys.path:
		sys.path.insert(0, str(p))
from digital_twin_armigo.core.local_paths import local_path

DEFAULT_TEACHER = local_path("scratch", "vla-pilot-val/batches")
WIDTH, HEIGHT = 640, 480
TOP_CROP = (96, 0, 512, 416)  # constants.TOP_CROP (kept literal: the Isaac Python imports numpy only)
MJ_VARIANTS = ("mj", "mj2", "mjflat")


def variants(rtx_names: list[str]) -> list[str]:
	return [*MJ_VARIANTS, *(f"{n}{s}" for n in rtx_names for s in ("", "_top", "_wrist"))]


def close_frame(grip_target: np.ndarray, start: int, end: int) -> int | None:
	"""As ``diag_grasp_precision.close_frame``: first frame where the gripper target is half-way to its segment min."""
	seg = np.asarray(grip_target[start:end], dtype=np.float64)
	if seg.size < 2:
		return None
	g0, gmin = float(seg[0]), float(seg.min())
	if g0 - gmin < 1e-3:
		return None
	idx = np.nonzero(seg <= g0 - 0.5 * (g0 - gmin))[0]
	return None if idx.size == 0 else start + int(idx[0])


# --------------------------------------------------------------------------------------------- record (.venv)


class _Stop(Exception):
	"""Raised once the first grasp segment is over: ends the replay early."""


class RecordedScorer:
	"""Returns the teacher's recorded detector scores in order, so the replay takes the teacher's scan decisions."""

	def __init__(self, events: list[dict]):
		self.scores = [
			(e["observation"]["camera"], float(e["observation"]["score"]))
			for e in events
			if e["kind"] == "view" and e.get("observation", {}).get("score") is not None
		]
		self.thr = {
			e["observation"]["camera"]: float(e["observation"]["threshold"])
			for e in events
			if e["kind"] == "view" and "observation" in e
		}
		self.i = 0

	def threshold(self, camera):
		return self.thr.get(camera, 0.0)

	def score(self, camera, image):
		cam, s = self.scores[self.i]
		if cam != camera:
			raise RuntimeError(f"recorded score {self.i} is for {cam}, replay asks {camera}")
		self.i += 1
		return s

	def close(self):
		pass


def _teacher_index(root: Path) -> dict[tuple, Path]:
	out = {}
	for t in sorted(root.glob("batch-*/raw/case-*/task.json")):
		case = tuple(json.loads(t.read_text(encoding="utf-8"))["case"][:3])
		out[case] = t.parent
	return out


def _first_grasp(events: list[dict]) -> dict[str, Any]:
	for e in events:
		if e["kind"] == "segment" and e["segment_kind"] == "grasp":
			end = next(x for x in events if x["kind"] == "segment_end" and x["id"] == e["id"])
			return {"id": int(e["id"]), "start": int(e["frame"]), "frames": int(end["frames"]), "reason": end["reason"]}
	raise ValueError("no grasp segment")


def _flat_materials(m):
	"""Context manager: every RGB texture of ``m`` replaced by its mean colour (as ``render_dataset._scene_nodes``)."""
	import contextlib

	@contextlib.contextmanager
	def cm():
		texid, rgba = m.mat_texid.copy(), m.mat_rgba.copy()
		try:
			for mat in range(m.nmat):
				tex = int(m.mat_texid[mat][1])
				if tex < 0:
					continue
				adr = int(m.tex_adr[tex])
				n = int(m.tex_width[tex]) * int(m.tex_height[tex]) * int(m.tex_nchannel[tex])
				pix = m.tex_data[adr : adr + n].reshape(-1, int(m.tex_nchannel[tex]))[:, :3].astype(float) / 255.0
				m.mat_rgba[mat][:3] = rgba[mat][:3] * pix.mean(axis=0)
				m.mat_texid[mat][:] = -1
			yield
		finally:
			m.mat_texid[:] = texid
			m.mat_rgba[:] = rgba

	return cm()


def record_case(case: tuple, tdir: Path, run: Path, stride: int) -> dict[str, Any]:
	from render_dataset import _camera_fovy, _geom_poses, _scene_nodes

	from digital_twin_armigo.agent.student_rollout import ReplayPolicy, StudentTwin
	from digital_twin_armigo.agent.twin_graph import Policy, build_graph
	from digital_twin_armigo.agent.twin_mujoco import sample_case
	from digital_twin_armigo.agent.twin_record import EpisodeTrace

	events = [json.loads(line) for line in (tdir / "events.jsonl").read_text(encoding="utf-8").splitlines() if line]
	g = _first_grasp(events)
	with np.load(tdir / "branch-0" / "actions.npz", allow_pickle=False) as z:
		seg_actions = z["action_f64"][g["start"] : g["start"] + g["frames"]].copy()
	c = close_frame(seg_actions[:, 5], 0, len(seg_actions))
	anchors = sorted(set(range(0, g["frames"], stride)) | ({c} if c is not None else set()))
	from digital_twin_armigo.agent.student_rollout import ReplayMismatch
	from digital_twin_armigo.agent.twin_record import policy_inputs

	def strip(d: dict) -> dict:
		# The val teacher traces predate the ``roll_deg`` policy param (see backfill_segment_roll.py); the instruction
		# text mentions it. The live task (current code, what the closed-loop eval sends) is what the model gets.
		d = dict(d)
		d.pop("instruction", None)
		if isinstance(d.get("params"), dict):
			d["params"] = {k: v for k, v in d["params"].items() if k != "roll_deg"}
		d.pop("roll_deg", None)
		return d

	class Replay(ReplayPolicy):
		def start(self, task, segment_id):
			self.index += 1
			recorded = policy_inputs(self.segments[self.index].segment)
			if strip(task) != strip(recorded) or segment_id != self.index:
				raise ReplayMismatch(f"segment {segment_id}: student task {task} != recorded {recorded}")

		def check_segment(self, segment, segment_id):
			rec = self.segments[segment_id]
			a_, b_ = strip(json.loads(segment.key())), strip(json.loads(rec.segment.key()))
			if a_ != b_:
				raise ReplayMismatch(f"segment {segment_id}: student {a_} != recorded {b_}")

	inner = Replay.from_trace(tdir)
	keep: dict[str, list] = {}
	twin_box: dict[str, Any] = {}
	img_check: list[dict] = []

	def push(key, val):
		keep.setdefault(key, []).append(np.array(val, copy=True))

	class Capture:
		def start(self, task, segment_id):
			if segment_id > g["id"]:
				raise _Stop
			inner.start(task, segment_id)
			if segment_id == g["id"]:
				twin_box["task"] = dict(task)

		def act(self, obs):
			step = inner.act(obs)
			if obs.segment_id == g["id"] and obs.segment_frame in anchors and not step.done:
				cell = twin_box["twin"].cell
				imgs = obs.images()
				push("mj_top", imgs["top_rgb"])
				push("mj_wrist", imgs["wrist"])
				push("depth", imgs["top_depth"])
				t2, w2 = cell.rgb("top").copy(), cell.rgb("wrist_cam").copy()
				push("mj2_top", t2)
				push("mj2_wrist", w2)
				with _flat_materials(cell.model):
					push("mjflat_top", cell.rgb("top").copy())
					push("mjflat_wrist", cell.rgb("wrist_cam").copy())
				for cam, a, b in (("top", imgs["top_rgb"], t2), ("wrist", imgs["wrist"], w2)):
					d = np.abs(a.astype(int) - b.astype(int))
					img_check.append(
						{
							"frame": int(obs.segment_frame),
							"cam": cam,
							"max": int(d.max()),
							"px": int((d > 0).any(-1).sum()),
						}
					)
				gp_top, cp_top = _geom_poses(cell, cell.data, twin_box["geoms"], "top")
				_, cp_wrist = _geom_poses(cell, cell.data, twin_box["geoms"], "wrist_cam")
				push("poses", gp_top)
				push("cam_top", cp_top)
				push("cam_wrist", cp_wrist)
				push("q", obs.q)
				push("q_prev", obs.q if obs.q_prev is None else obs.q_prev)
				push("prev_action", obs.prev_action)
				push("gripper_cmd", obs.gripper_cmd)
				push("segment_frame", obs.segment_frame)
			return step

	rdir = run / "replay" / f"{case[0]}"
	if rdir.exists():
		shutil.rmtree(rdir)
	trace = EpisodeTrace(rdir, video=True)  # the teacher recorded with video on: same depth-noise RNG stream
	twin = StudentTwin(
		sample_case(*case),
		RecordedScorer(events),
		trace,
		Capture(),
		segment_monitor=inner.check_segment,
		sensing="realistic",
	)
	twin_box["twin"] = twin
	twin_box["geoms"], nodes = _scene_nodes(twin.cell, run)
	m = twin.cell.model
	fovy = {c_: _camera_fovy(m, twin.cell.camera_id(c_)) for c_ in ("top", "wrist_cam")}
	try:
		build_graph(twin, Policy()).invoke({}, config={"recursion_limit": 64})
		raise RuntimeError("episode ended before the grasp segment finished")
	except _Stop:
		pass
	finally:
		twin.close()
		shutil.rmtree(rdir, ignore_errors=True)
	if inner.state_mismatches:
		raise RuntimeError(f"{case}: replay diverged from the teacher ({inner.state_mismatches} state mismatches)")
	arrays = {k: np.stack(v) for k, v in keep.items()}
	meta = {
		"case": list(case),
		"teacher_dir": str(tdir),
		"grasp": g,
		"close_seg_frame": c,
		"task": twin_box["task"],
		"teacher_actions": seg_actions.tolist(),
		"nodes": nodes,
		"fovy": fovy,
		"replay_max_state_error": inner.max_state_error,
		"rerender_check": img_check,
	}
	np.savez_compressed(run / "states" / f"{case[0]}.npz", meta=json.dumps(meta), **arrays)
	return meta


def cmd_record(a) -> None:
	from digital_twin_armigo.vla.contract import STUDENT_CAMERA_NAMES  # noqa: F401  (fails fast outside the repo)

	suite = json.loads((ROOT / "config/vla/val.json").read_text(encoding="utf-8"))["cases"]
	idx = _teacher_index(a.teacher)
	cases = [tuple(c[:3]) for c in suite if tuple(c[:3]) in idx]
	if a.cases:
		cases = [c for c in cases if c[0] in set(a.cases)]
	cases = cases[: a.n]
	(a.run / "states").mkdir(parents=True, exist_ok=True)
	for case in cases:
		if (a.run / "states" / f"{case[0]}.npz").exists():
			continue
		t0 = time.perf_counter()
		meta = record_case(case, idx[case], a.run, a.stride)
		chk = meta["rerender_check"]
		print(
			f"{case}: grasp {meta['grasp']['frames']} frames, close {meta['close_seg_frame']}, "
			f"{len(chk) // 2} anchors, rerender max diff {max(c['max'] for c in chk)} "
			f"(max {max(c['px'] for c in chk)} px), {time.perf_counter() - t0:.0f}s",
			flush=True,
		)


# --------------------------------------------------------------------------------------------- render (Isaac)


def cmd_render(a) -> None:
	import cv2

	files = sorted((a.run / "states").glob("*.npz"))
	(a.run / a.name).mkdir(exist_ok=True)
	(a.run / "debug" / a.name).mkdir(parents=True, exist_ok=True)
	files = [f for f in files if not (a.run / a.name / f.name).exists()]
	if a.limit:
		files = files[: a.limit]
	if not files:
		print("nothing to render")
		return
	os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
	from isaacsim import SimulationApp

	app = SimulationApp({"headless": True, "renderer": "PathTracing", "width": WIDTH, "height": HEIGHT})
	try:
		import carb
		import omni.replicator.core as rep
		import omni.usd
		from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, Vt

		settings = carb.settings.get_settings()
		settings.set("/rtx/rendermode", "PathTracing")
		settings.set("/rtx/pathtracing/spp", 32)
		settings.set("/rtx/pathtracing/totalSpp", a.spp)
		settings.set("/omni/replicator/captureOnPlay", False)
		rep.orchestrator.set_capture_on_play(False)
		mesh_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
		t_start = time.perf_counter()
		for f in files:
			with np.load(f, allow_pickle=False) as z:
				meta = json.loads(str(z["meta"]))
				poses, cams = z["poses"], {"top": z["cam_top"], "wrist": z["cam_wrist"]}
				seg_frames = z["segment_frame"]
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
					else:  # a thin slab whose TOP face is the plane: flat table markers (z ~ 0.4 mm) stay visible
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
			for name, mj_name in (("top", "top"), ("wrist", "wrist_cam")):
				cam = UsdGeom.Camera.Define(stage, f"/World/Cam_{name}")
				cam.CreateFocalLengthAttr(20.955)
				cam.CreateClippingRangeAttr(Gf.Vec2f(0.005, 100))
				vert_ap = float(2 * 20.955 * np.tan(np.deg2rad(meta["fovy"][mj_name]) / 2))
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
			out = {"top": [], "wrist": []}
			for i in range(len(poses)):
				for op, p in zip(xforms, poses[i], strict=True):
					op[0].Set(Gf.Vec3d(*p[:3]))
					op[1].Set(Gf.Quatd(float(p[6]), Gf.Vec3d(*p[3:6])))
				for name, ops in cam_ops.items():
					cp = cams[name][i]
					ops[0].Set(Gf.Vec3d(*cp[:3]))
					ops[1].Set(Gf.Quatd(float(cp[6]), Gf.Vec3d(*cp[3:6])))
				# The annotator returns the frame of the PREVIOUS stage update (isaac_render_crops.py): push the new
				# poses through the renderer before the capture that is kept.
				for _ in range(a.flush_steps):
					app.update()
				for attempt in range(6):
					rep.orchestrator.step(rt_subframes=max(1, a.spp // 32), delta_time=0.0)
					got = {name: np.asarray(annots[name].get_data()) for name in out}
					if all(g_.ndim == 3 for g_ in got.values()):
						break
					# a fresh render product returns an empty buffer for its first capture(s); the poses are already
					# flushed, so a repeated capture shows the same state
				else:
					raise RuntimeError(
						f"{f.stem} anchor {i}: annotator returned no image: { {k: v.shape for k, v in got.items()} }"
					)
				for name, frames in out.items():
					frames.append(np.ascontiguousarray(got[name][:, :, :3], dtype=np.uint8))
			np.savez_compressed(a.run / a.name / f.name, top=np.stack(out["top"]), wrist=np.stack(out["wrist"]))
			with np.load(f, allow_pickle=False) as z:
				for i in sorted({0, len(poses) // 2, len(poses) - 1}):
					row = []
					for name in ("top", "wrist"):
						mj = z[f"mj_{name}"][i]
						rt = out[name][i]
						blend = (0.5 * mj.astype(float) + 0.5 * rt.astype(float)).astype(np.uint8)
						row.append(np.concatenate([mj, rt, blend], axis=1))
					img = np.concatenate(row, axis=0)
					cv2.imwrite(
						str(a.run / "debug" / a.name / f"{f.stem}_f{int(seg_frames[i]):02d}.jpg"),
						cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
						[cv2.IMWRITE_JPEG_QUALITY, 85],
					)
			print(f"{f.stem}: {len(poses)} anchors x 2 cams ({time.perf_counter() - t_start:.0f}s)", flush=True)
	except BaseException:
		import traceback

		traceback.print_exc()
		sys.stderr.flush()
		raise
	finally:
		app.close()


# --------------------------------------------------------------------------------------------- predict (LeRobot)


def _variant_images(z, rtx: dict[str, dict], v: str, i: int) -> dict[str, np.ndarray]:
	"""Full-frame images of variant ``v`` at anchor ``i``; ``NAME_top`` / ``NAME_wrist``: only that camera from NAME."""
	if v in MJ_VARIANTS:
		top, wrist = z[f"{v}_top"], z[f"{v}_wrist"]
	else:
		only = next((c for c in ("top", "wrist") if v.endswith(f"_{c}")), "")
		r = rtx[v.removesuffix(f"_{only}") if only else v]
		top = r["top"] if only in ("", "top") else z["mj_top"]
		wrist = r["wrist"] if only in ("", "wrist") else z["mj_wrist"]
	return {"top_rgb": top[i], "wrist": wrist[i], "top_depth": z["depth"][i]}


def cmd_predict(a) -> None:
	from types import SimpleNamespace

	from digital_twin_armigo.vla.client_policy import ChunkClientPolicy
	from digital_twin_armigo.vla.server import LocalChunkPredictor

	predictor = LocalChunkPredictor.from_checkpoint(a.ckpt, device=a.device)
	client = ChunkClientPolicy(predictor, mode="sync")
	(a.run / "pred").mkdir(exist_ok=True)
	for f in sorted((a.run / "states").glob("*.npz")):
		if (a.run / "pred" / f.name).exists():
			continue
		if not all((a.run / n / f.name).exists() for n in a.rtx):
			print(f"{f.stem}: RTX render missing, skipped")
			continue
		rtx = {}
		for n in a.rtx:
			with np.load(a.run / n / f.name) as r:
				rtx[n] = {k: r[k] for k in r.files}
		with np.load(f, allow_pickle=False) as z:
			meta = json.loads(str(z["meta"]))
			z = {k: z[k] for k in z.files}
		out: dict[str, list] = {}
		for i in range(len(z["segment_frame"])):
			for v in variants(a.rtx):
				imgs = _variant_images(z, rtx, v, i)
				obs = SimpleNamespace(
					task=meta["task"],
					images=lambda imgs=imgs: imgs,
					q=z["q"][i],
					q_prev=z["q_prev"][i],
					prev_action=z["prev_action"][i],
					gripper_cmd=float(z["gripper_cmd"][i]),
					segment_frame=int(z["segment_frame"][i]),
				)
				res = predictor.predict(client._build_payload(obs))
				out.setdefault(f"{v}_actions", []).append(np.asarray(res["actions"], dtype=np.float64))
				out.setdefault(f"{v}_probs", []).append(np.asarray(res["end_step_probs"], dtype=np.float64))
		np.savez_compressed(a.run / "pred" / f.name, **{k: np.stack(v) for k, v in out.items()})
		print(f"{f.stem}: {len(z['segment_frame'])} anchors x {len(variants(a.rtx))} variants", flush=True)
	client.close()


# --------------------------------------------------------------------------------------------- report


def _anchor_metrics(meta: dict, sf: int, P: np.ndarray, probs: np.ndarray, Pmj: np.ndarray) -> dict[str, Any]:
	T = np.asarray(meta["teacher_actions"])
	L, H = len(T), P.shape[0]
	n = min(H, L - sf)
	c = meta["close_seg_frame"]
	true_k = (L - sf) if (L - sf) <= H else H + 1
	k_hat = int(np.argmax(probs))
	row = {
		"sf": sf,
		"a0": float(np.abs(P[0, :3] - T[sf, :3]).mean()),
		"chunk": float(np.abs(P[:n, :3] - T[sf : sf + n, :3]).mean()),
		"d_mj": float(np.abs(P[:n, :3] - Pmj[:n, :3]).mean()),
		"d_mj_max": float(np.abs(P[:n, :3] - Pmj[:n, :3]).max()),
		"grip0": float(P[0, 5]),
		"grip0_t": float(T[sf, 5]),
		"k_hat": k_hat,
		"true_k": true_k,
		"p_true": float(probs[true_k]),
		"p_khat": float(probs[k_hat]),
	}
	if c is not None and sf < c and c - sf < H:
		row["close"] = float(np.abs(P[c - sf, :3] - T[c, :3]).mean())
		row["grip_close"] = float(P[c - sf, 5])
		row["grip_close_t"] = float(T[c, 5])
	return row


def _edge_alignment(mj: np.ndarray, rt: np.ndarray) -> float:
	"""Fraction of MuJoCo edge pixels with an RTX edge within 2 px (pose/lag check; colours do not matter)."""
	import cv2

	e1 = cv2.Canny(cv2.cvtColor(mj, cv2.COLOR_RGB2GRAY), 40, 120) > 0
	e2 = cv2.Canny(cv2.cvtColor(rt, cv2.COLOR_RGB2GRAY), 40, 120) > 0
	e2 = cv2.dilate(e2.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
	return float((e1 & e2).sum() / max(e1.sum(), 1))


def cmd_report(a) -> None:
	names = list(a.rtx)
	vs = variants(names)
	rows: list[dict] = []
	align: list[dict] = []
	for f in sorted((a.run / "pred").glob("*.npz")):
		with np.load(a.run / "states" / f.name, allow_pickle=False) as z, np.load(f) as p:
			meta = json.loads(str(z["meta"]))
			sfs = z["segment_frame"]
			z = {k: z[k] for k in ("mj_top", "mj_wrist")}
			p = {k: p[k] for k in p.files}
		for n in names:
			with np.load(a.run / n / f.name) as r:
				for i, sf in enumerate(sfs):
					for cam in ("top", "wrist"):
						same = _edge_alignment(z[f"mj_{cam}"][i], r[cam][i])
						prev = _edge_alignment(z[f"mj_{cam}"][i - 1], r[cam][i]) if i > 0 else float("nan")
						align.append(
							{"case": meta["case"][0], "rtx": n, "sf": int(sf), "cam": cam, "same": same, "prev": prev}
						)
		for i, sf in enumerate(sfs):
			if sf > a.max_seg_frame:
				continue
			for v in vs:
				m = _anchor_metrics(meta, int(sf), p[f"{v}_actions"][i], p[f"{v}_probs"][i], p["mj_actions"][i])
				rows.append({"case": meta["case"][0], "v": v, **m})
	(a.run / "metrics.json").write_text(json.dumps({"rows": rows, "align": align}, indent=0), encoding="utf-8")

	def agg(sel: list[dict], key: str) -> float:
		vals = [r[key] for r in sel if key in r]
		return float(np.mean(vals)) if vals else float("nan")

	def by(**kw):
		return [r for r in rows if all(r[k] == v for k, v in kw.items())]

	def f4(x):
		return f"{x:.4f}"

	cases = sorted({r["case"] for r in rows})
	sfs = sorted({r["sf"] for r in rows})
	main_, cmp_ = ["mj", *names], ["mj2", "mjflat", *names]
	L = []
	L.append(f"Run `{a.run}`: {len(cases)} val layouts, {len(by(v='mj'))} anchor frames of the first grasp segment ")
	L.append(f"(segment frames 0..{a.max_seg_frame}, every 10th plus the teacher close frame).\n")
	L.append(
		"Errors: mean absolute j0-j2 (pan, lift, elbow), rad. `a0`: first predicted target vs the teacher target of "
		"that frame. `chunk`: the predicted chunk vs the teacher targets up to the segment end. `close`: the chunk step "
		"that lands on the teacher close frame (as `diag_grasp_precision.py open`). `d_mj`: mean |prediction - "
		"prediction on the recorded MuJoCo frame| over the chunk, i.e. how far the renderer moves the action. Gripper: "
		"first predicted gripper target (rad). End step: `k_hat` = argmax of the end-step head, `P(true)` = its "
		"probability on the teacher's true end step.\n"
	)
	L.append(
		"Variants: `mj` the recorded MuJoCo frame (what closed-loop eval sends); `mj2` a second MuJoCo render of the "
		"same state (shadow-edge noise, the floor); `mjflat` MuJoCo with every texture replaced by its mean colour "
		"(the material simplification the Isaac replay makes); "
		+ ", ".join(f"`{n}`" for n in names)
		+ " both cameras Isaac RTX path traced (`NAME_top` / `NAME_wrist`: only that camera). Depth, state and task "
		"always MuJoCo.\n"
	)
	L.append("## Overall (mean over anchors)\n")
	L.append(
		"| variant | a0 | chunk | close | d_mj mean | d_mj max | abs(grip0 - teacher) | abs(k_hat - true k) | P(true end) |"
	)
	L.append("|---|---|---|---|---|---|---|---|---|")
	for v in vs:
		s_ = by(v=v)
		gd = float(np.mean([abs(r["grip0"] - r["grip0_t"]) for r in s_]))
		kd = float(np.mean([abs(r["k_hat"] - r["true_k"]) for r in s_]))
		L.append(
			f"| {v} | {f4(agg(s_, 'a0'))} | {f4(agg(s_, 'chunk'))} | {f4(agg(s_, 'close'))} | {f4(agg(s_, 'd_mj'))} | "
			f"{f4(max(r['d_mj_max'] for r in s_))} | {f4(gd)} | {kd:.1f} | {agg(s_, 'p_true'):.3f} |"
		)
	L.append("\n## Per layout (mean over its anchors)\n")
	L.append(
		"| layout | "
		+ " | ".join(f"chunk {v}" for v in main_)
		+ " | "
		+ " | ".join(f"close {v}" for v in main_)
		+ " | "
		+ " | ".join(f"d_mj {v}" for v in cmp_)
		+ " | P(true end) "
		+ " / ".join(main_)
		+ " |"
	)
	L.append("|---" * (1 + 2 * len(main_) + len(cmp_) + 1) + "|")
	for c in cases:
		L.append(
			f"| {c} | "
			+ " | ".join(f4(agg(by(case=c, v=v), "chunk")) for v in main_)
			+ " | "
			+ " | ".join(f4(agg(by(case=c, v=v), "close")) for v in main_)
			+ " | "
			+ " | ".join(f4(agg(by(case=c, v=v), "d_mj")) for v in cmp_)
			+ " | "
			+ " / ".join(f"{agg(by(case=c, v=v), 'p_true'):.2f}" for v in main_)
			+ " |"
		)
	L.append("\n## Per segment frame (mean over layouts)\n")
	L.append(
		"| seg frame | n | "
		+ " | ".join(f"a0 {v}" for v in main_)
		+ " | "
		+ " | ".join(f"d_mj {v}" for v in cmp_)
		+ " | grip0 teacher / "
		+ " / ".join(main_)
		+ " | k_hat true / "
		+ " / ".join(main_)
		+ " | P(true end) "
		+ " / ".join(main_)
		+ " |"
	)
	L.append("|---" * (2 + len(main_) + len(cmp_) + 3) + "|")
	for sf in sfs:
		m = by(sf=sf, v="mj")
		L.append(
			f"| {sf} | {len(m)} | "
			+ " | ".join(f4(agg(by(sf=sf, v=v), "a0")) for v in main_)
			+ " | "
			+ " | ".join(f4(agg(by(sf=sf, v=v), "d_mj")) for v in cmp_)
			+ " | "
			+ f"{agg(m, 'grip0_t'):.3f} / "
			+ " / ".join(f"{agg(by(sf=sf, v=v), 'grip0'):.3f}" for v in main_)
			+ " | "
			+ f"{agg(m, 'true_k'):.1f} / "
			+ " / ".join(f"{agg(by(sf=sf, v=v), 'k_hat'):.1f}" for v in main_)
			+ " | "
			+ " / ".join(f"{agg(by(sf=sf, v=v), 'p_true'):.3f}" for v in main_)
			+ " |"
		)
	L.append("\n## Render alignment check\n")
	for n in names:
		sel = [x for x in align if x["rtx"] == n]
		same = [x["same"] for x in sel]
		prev = [x["prev"] for x in sel if np.isfinite(x["prev"])]
		L.append(
			f"- `{n}`: fraction of MuJoCo edge pixels with an RTX edge within 2 px, same anchor {np.mean(same):.3f} "
			f"(min {np.min(same):.3f}); against the previous anchor's MuJoCo frame {np.mean(prev):.3f}."
		)
	L.append(
		"\nA one-pose render lag would make the previous anchor match better. Debug frames (MuJoCo | RTX | blend; top "
		"row top camera, bottom row wrist) in `debug/NAME/`."
	)
	(a.run / "TABLES.md").write_text("\n".join(L) + "\n", encoding="utf-8")
	print("\n".join(L))


def main(argv: list[str] | None = None) -> int:
	p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	sub = p.add_subparsers(dest="cmd", required=True)
	r = sub.add_parser("record")
	r.add_argument("--run", type=Path, required=True)
	r.add_argument("--teacher", type=Path, default=DEFAULT_TEACHER)
	r.add_argument("--n", type=int, default=16)
	r.add_argument("--cases", type=int, nargs="*", default=None, help="only these case seeds")
	r.add_argument("--stride", type=int, default=10, help="anchor every N segment frames (plus the close frame)")
	d = sub.add_parser("render")
	d.add_argument("--run", type=Path, required=True)
	d.add_argument("--spp", type=int, default=64)
	d.add_argument("--dome", type=float, default=650.0)
	d.add_argument("--key", type=float, default=3500.0)
	d.add_argument("--flush-steps", type=int, default=2)
	d.add_argument("--limit", type=int, default=0)
	d.add_argument("--name", default="rtx", help="output folder (and variant name) of this render")
	q = sub.add_parser("predict")
	q.add_argument("--run", type=Path, required=True)
	q.add_argument("--ckpt", type=Path, required=True)
	q.add_argument("--device", default="cuda")
	q.add_argument("--rtx", nargs="+", default=["rtx"], help="RTX render folders; the first is the main one")
	t = sub.add_parser("report")
	t.add_argument("--run", type=Path, required=True)
	t.add_argument("--rtx", nargs="+", default=["rtx"], help="RTX render folders; the first is the main one")
	t.add_argument("--max-seg-frame", type=int, default=89, help="ignore anchors past this frame (long failed grasps)")
	a = p.parse_args(argv)
	if a.cmd == "render" and a.flush_steps < 2:
		p.error("--flush-steps must be >= 2 (RTX frames lag one pose behind otherwise)")
	{"record": cmd_record, "render": cmd_render, "predict": cmd_predict, "report": cmd_report}[a.cmd](a)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
