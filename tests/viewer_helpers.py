"""Graph and event fixtures shared by the viewer and inventory-view tests."""

from __future__ import annotations

NODES = ["prepare", "choose_view", "scan_wrist", "evaluate"]
EDGES = [["prepare", "choose_view"], ["choose_view", "scan_wrist"], ["scan_wrist", "evaluate"]]


def _events():
	rows = [
		("node", "prepare", 0, 0.0, 0.5),
		("node", "choose_view", 30, 1.0, 1.0),
		("decision", "choose_view", 30, 1.0, 1.4),
		("node", "scan_wrist", 30, 1.0, 1.5),
		("node", "evaluate", 90, 3.0, 4.0),
	]
	out = []
	for seq, (kind, node, frame, sim, wall) in enumerate(rows):
		e = {
			"seq": seq,
			"kind": kind,
			"node": node,
			"branch": 0,
			"frame": frame,
			"sim_time_s": sim,
			"wall_time_s": wall,
		}
		if kind == "decision":
			e.update(
				choice="scan_wrist", source="llm", latency_s=0.4, fallback_reason=None, attempts=1, prompt_tokens=10
			)
		out.append(e)
	return out
