"""Record genuine agent runs for the homepage's 3D scene and export the chosen one.

Unlike ``render_isaac_hero.py`` (a script decides every step), the order of actions here comes from the LangGraph state
machine (``agent.twin_graph.build_graph``) in realistic sensing: camera images, the LoRA cross detector, and the local
Qwen whenever ``choose_view`` has more than one allowed action, plus its vote on which blob is the brick. The arm motions
inside each node are the scripted skills. The scene (bowls left and right, one blue 2x4 brick, cross underneath) is set
here; the agent is not told where anything is.

	bash scripts/agent/serve_armigo_qwen.sh 8038                                             # in WSL
	.venv/Scripts/python scripts/media/record_agent_hero.py run --out DIR --seeds 1 2 3      # MuJoCo, about a minute each
	.venv/Scripts/python scripts/media/record_agent_hero.py export --out DIR --seed 2        # track, events, raw 3D, sheet
	node build.mjs DIR/raw DIR/hero3d                                                        # in scripts/media/hero3d
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from digital_twin_armigo.agent import twin_mcp
from digital_twin_armigo.agent.llm import OpenAICompatLLM, server_reachable
from digital_twin_armigo.agent.student_rollout import ExpertTracer
from digital_twin_armigo.agent.twin_graph import Policy
from digital_twin_armigo.agent.twin_mujoco import sample_case
from digital_twin_armigo.core.constants import BRICK_COLOURS, DUPLO_2X4

BOTTOM = 5
GREEN_XY, PINK_XY = (0.21, 0.172), (0.21, -0.172)  # as in the scripted clip
DETECTOR = ROOT / "results/anomaly/models-sup/sup-v7bot.json"
FPS = 30


def scene(seed: int, face: int = BOTTOM):
	"""``sample_case`` (light, table, cross drawing, fixed cameras) with the homepage's bowls and a blue 2x4 brick."""
	layout = sample_case(seed, True, face)
	rng = np.random.default_rng([seed, 0xE40])
	layout.green, layout.pink = GREEN_XY, PINK_XY
	layout.brick_xy = (float(rng.uniform(0.20, 0.255)), float(rng.uniform(-0.03, 0.03)))
	layout.brick_yaw_deg = float(rng.uniform(-90, 90))
	layout.brick_size = DUPLO_2X4
	layout.brick_rgb = BRICK_COLOURS[2]
	return layout


class LoggedLLM(OpenAICompatLLM):
	"""Keeps every request (without the picture) and the raw reply."""

	def __init__(self, *a, **kw):
		super().__init__(*a, **kw)
		self.calls: list[dict] = []
		self.twin = None

	def chat(self, messages, *, json_schema=None):
		row = {
			"node": self.twin.node,
			"frame": self.twin.total_frames,
			"model": self.model,
			"messages": [
				m
				if isinstance(m["content"], str)
				else {**m, "content": [c if c["type"] == "text" else {"type": c["type"]} for c in m["content"]]}
				for m in messages
			],
			"json_schema": json_schema,
		}
		self.calls.append(row)
		try:
			res = super().chat(messages, json_schema=json_schema)
		except Exception as e:
			row["error"] = f"{type(e).__name__}: {e}"
			raise
		row.update(reply=res.content, latency_s=round(res.latency_s, 3), prompt_tokens=res.prompt_tokens)
		return res


class RecordedTwin(ExpertTracer):
	"""The unchanged agent back end; it also notes the joint angles and the brick pose after every simulated frame."""

	last: RecordedTwin | None = None

	def __init__(self, *a, **kw):
		self.rec = {k: [] for k in ("q", "brick", "quat", "stage")}
		self.node = ""
		if kw.get("llm") is not None:
			kw["llm"].twin = self
		super().__init__(*a, perception_llm=kw.get("llm"), **kw)
		RecordedTwin.last = self
		self._note("prepare")  # frame 0: the scene before the first command

	def _note(self, stage):
		self.rec["q"].append(self.cell.joints().copy())
		self.rec["brick"].append(self.cell.brick_pos().copy())
		self.rec["quat"].append(self.cell.brick_quat_xyzw().copy())
		self.rec["stage"].append(stage)

	def _apply_target(self, obs, target, phase):
		out = super()._apply_target(obs, target, phase)
		self._note(self.node)
		return out


def timeline(trace_events, llm_calls, last_frame, result) -> list[dict]:
	"""One row per node entered, from the events the run itself logged. Ground-truth diagnostics are left out."""
	starts = [e for e in trace_events if e["kind"] == "node"]
	rows = []
	for i, e in enumerate(starts):
		nxt = starts[i + 1] if i + 1 < len(starts) else None
		inside = [x for x in trace_events if x["seq"] > e["seq"] and (nxt is None or x["seq"] < nxt["seq"])]
		row = {"node": e["node"], "start_frame": e["frame"], "end_frame": nxt["frame"] if nxt else last_frame}
		calls = [c for c in llm_calls if c["entry"] == i]
		for x in inside:
			if x["kind"] == "decision":
				row["decision"] = {
					"allowed": x["choices"],
					"chosen": x["choice"],
					"by": {"llm": "qwen", "policy": "rule: only one action allowed"}.get(x["source"], x["source"]),
					"fallback_reason": x["fallback_reason"],
				}
			elif x["kind"] in ("view", "detector_error"):
				o = x["observation"]
				keep = {k: o.get(k) for k in ("id", "camera", "faces", "score", "threshold")}
				passed = o.get("score") is not None and o["score"] >= o["threshold"]
				row.setdefault("views", []).append({"frame": x["frame"], **keep, "cross_found": passed})
			elif x["kind"] in ("failure", "retry", "retried", "abstain", "view_unavailable", "placement_check"):
				row.setdefault("other", []).append({k: v for k, v in x.items() if k not in ("seq", "wall_time_s")})
			elif x["kind"] == "brick_localised":
				skip = ("seq", "wall_time_s", "error_xy_mm")  # the last one is a ground-truth diagnostic
				row["localised"] = {k: v for k, v in x.items() if k not in skip}
		if calls:
			row["qwen"] = [{k: c.get(k) for k in ("reply", "error", "latency_s", "prompt_tokens")} for c in calls]
		if e["node"] == "choose_view" and "decision" not in row:
			row["decision"] = {
				"allowed": ["place"],
				"chosen": nxt["node"] if nxt else None,
				"by": "rule: the views decide the label, or no view is left",
			}
		if e["node"] == "evaluate":
			row["result"] = {k: result.get(k) for k in ("verdict", "label", "label_correct", "destination", "retries")}
		rows.append(row)
	return rows


def cmd_run(a):
	if not server_reachable(a.llm_url):
		raise SystemExit(f"no language model at {a.llm_url}")
	a.out.mkdir(parents=True, exist_ok=True)
	log = a.out / "attempts.json"
	attempts = json.loads(log.read_text(encoding="utf-8")) if log.exists() else []
	llm = LoggedLLM(a.llm_url, a.model, max_tokens=96, timeout_s=60, retries=0, json_mode=True, max_model_len=16384)
	service = twin_mcp.TwinService(
		a.out / "service",
		a.detector,
		llm=llm,
		sensing="realistic",
		agent_options={
			"strategy": "A",
			"max_scored_views": 6,
			"localise": a.localise,
			"drift_alarm": False,
			"boundary": "belief_cell",
		},
	)
	service._twin_type = lambda: (RecordedTwin, ())
	twin_mcp.sample_case = lambda seed, positive, face, options=None: scene(seed, face)
	try:
		for seed in a.seeds:
			path = a.out / "episodes" / f"seed-{seed:03d}-{a.localise}"
			if path.exists():
				print(f"{path} exists, skipped")
				continue
			llm.calls.clear()
			t0 = time.perf_counter()
			row = {"seed": seed, "localise": a.localise, "path": str(path)}
			try:
				result = service.run((seed, True, BOTTOM), Policy(), path, video=False, use_llm=True)
				twin = RecordedTwin.last
				events = [json.loads(s) for s in (path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
				n = len(twin.rec["q"])
				starts = [e["frame"] for e in events if e["kind"] == "node"]
				names = [e["node"] for e in events if e["kind"] == "node"]
				for c in llm.calls:  # which entry of the node made this call
					c["entry"] = max(
						i
						for i, (f, m) in enumerate(zip(starts, names, strict=True))
						if f <= c["frame"] and m == c["node"]
					)
				rows = timeline(events, llm.calls, n - 1, result)
				np.savez(path / "hero_track.npz", **{k: np.array(v) for k, v in twin.rec.items()})
				(path / "timeline.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
				(path / "llm_calls.json").write_text(json.dumps(llm.calls, indent=1), encoding="utf-8")
				row |= {
					"verdict": result["verdict"],
					"reasons": (result.get("health") or {}).get("reason_codes"),
					"label": result["label"],
					"destination": result["destination"],
					"retries": result["retries"],
					"rewinds": result["rewinds"],
					"failures": [f.get("code") for f in result["failures"]],
					"frames": n,
					"seconds": round((n - 1) / FPS, 1),
					"nodes": names,
					"llm": result["llm"],
				}
			except Exception as e:  # noqa: BLE001 - an attempt that breaks is logged like any other
				row |= {"verdict": "ERROR", "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}
			row["wall_s"] = round(time.perf_counter() - t0, 1)
			attempts.append(row)
			log.write_text(json.dumps(attempts, indent=1), encoding="utf-8")
			print(json.dumps({k: v for k, v in row.items() if k not in ("traceback", "llm")}), flush=True)
	finally:
		service.close()


def contact_sheet(layout, track, rows, path, hero):
	"""The recorded states from the front, the wrist and the top camera, with frame and node."""
	import cv2

	n = len(track["q"]) - 1
	picks = {0: "start", n: "end"}
	for r in rows:
		a, b = r["start_frame"], r["end_frame"]
		if b - a < 2:
			continue
		for f in (0.33, 0.66, 1.0):
			picks.setdefault(round(a + f * (b - a)), r["node"])
		for v in r.get("views", ()):
			s = "none" if v["score"] is None else f"{v['score']:.1f}/{v['threshold']:.1f}"
			picks[v["frame"]] = f"{r['node']} {v['camera']} {s}"
	cell = hero.mujoco_cell(layout)
	tiles = []
	try:
		for i, name in sorted(picks.items()):
			cell.set_joints(track["q"][i])
			cell.set_brick_pose(track["brick"][i], track["quat"][i])
			views = [
				cv2.resize(cv2.cvtColor(cell.rgb(c), cv2.COLOR_RGB2BGR), (300, 225))
				for c in ("front", "wrist_cam", "top")
			]
			t = np.vstack(views)
			cv2.putText(t, f"{i} {name}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
			cv2.putText(t, f"{i} {name}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
			tiles.append(t)
	finally:
		cell.close()
	per = 7
	tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % per)
	cv2.imwrite(str(path), np.vstack([np.hstack(tiles[k : k + per]) for k in range(0, len(tiles), per)]))


def cmd_export(a):
	import shutil

	from digital_twin_armigo.mujoco_cell import scene as mj_scene

	cross = mj_scene._cross_var_sample
	import export_hero_3d
	import render_isaac_hero as hero

	mj_scene._cross_var_sample = cross  # the scripted clip draws its own cross; keep the one the agent saw
	episode = a.out / "episodes" / f"seed-{a.seed:03d}-{a.localise}"
	track = np.load(episode / "hero_track.npz")
	rows = json.loads((episode / "timeline.json").read_text(encoding="utf-8"))
	n = len(track["q"])
	layout = scene(a.seed)
	layout.markers = []  # the episode takes the printed markers away after the calibration
	assert rows[0]["start_frame"] == 0 and rows[-1]["end_frame"] == n - 1
	assert all(p["end_frame"] == q["start_frame"] for p, q in zip(rows, rows[1:], strict=False))
	end = track["brick"][-1]
	off = float(np.hypot(*(end[:2] - np.array(PINK_XY))))
	assert off < 0.1 and end[2] < 0.055, f"the brick ends {off:.3f} m from the pink bowl's centre"
	attempt = next(r for r in json.loads((a.out / "attempts.json").read_text()) if r["path"] == str(episode))
	shutil.copyfile(episode / "hero_track.npz", a.out / "hero_track.npz")
	(a.out / "events.json").write_text(
		json.dumps(
			{
				"seed": a.seed,
				"frames": n,
				"last_frame": n - 1,
				"fps": FPS,
				"seconds": (n - 1) / FPS,
				"verdict": attempt["verdict"],
				"scene": {
					"green": GREEN_XY,
					"pink": PINK_XY,
					"brick_xy": layout.brick_xy,
					"brick_yaw_deg": layout.brick_yaw_deg,
					"cross_face": BOTTOM,
				},
				"brick_end": [round(float(v), 4) for v in end],
				"nodes": rows,
			},
			indent=1,
		),
		encoding="utf-8",
	)
	hero.make_layout = lambda *_: layout
	sys.argv = [
		"export_hero_3d.py",
		"--track",
		str(a.out / "hero_track.npz"),
		"--out",
		str(a.out / "raw"),
		"--every",
		str(a.every),
	]
	export_hero_3d.main()
	contact_sheet(layout, track, rows, a.out / "contact_sheet.jpg", hero)


def main():
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	sub = ap.add_subparsers(dest="cmd", required=True)
	run, export = sub.add_parser("run"), sub.add_parser("export")
	for p in (run, export):
		p.add_argument("--out", type=Path, required=True)
		p.add_argument("--localise", choices=("top", "vote"), default="vote")
	run.add_argument("--seeds", type=int, nargs="+", required=True)
	run.add_argument("--detector", type=Path, default=DETECTOR)
	run.add_argument("--llm-url", default="http://127.0.0.1:8038/v1")
	run.add_argument("--model", default="qwen3.8-vllm")
	export.add_argument("--seed", type=int, required=True)
	export.add_argument("--every", type=int, default=4)
	a = ap.parse_args()
	{"run": cmd_run, "export": cmd_export}[a.cmd](a)


if __name__ == "__main__":
	main()
