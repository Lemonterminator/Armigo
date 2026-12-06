"""Capture exact M3 inputs and compare deterministic action chunks on those inputs."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from digital_twin_armigo.vla.client_policy import RemoteChunkPredictor


class CapturingPredictor(RemoteChunkPredictor):
	"""Record the exact serialized policy inputs and outputs without changing a prediction."""

	def __init__(self, url: str) -> None:
		super().__init__(url, timeout_s=60.0)
		self.requests: list[dict] = []

	def _request_json(self, method, endpoint, body=None):
		result = super()._request_json(method, endpoint, body)
		if endpoint == "/predict" and body["task"].get("kind") in ("grasp", "lift"):
			self.requests.append(
				{
					"input": body,
					"actions": result["actions"],
					"predicted_end_step": result["predicted_end_step"],
				}
			)
		return result

	def write(self, path: Path) -> None:
		if self.requests:
			with gzip.open(path, "wt", encoding="utf-8", compresslevel=3) as fh:
				json.dump(self.requests, fh, separators=(",", ":"), allow_nan=False)


def trials(root: Path):
	for cond in ("static", "bias", "shift"):
		base = root / cond / "candidate"
		for line in (base / "results.jsonl").read_text(encoding="utf-8").splitlines():
			if line.strip():
				row = json.loads(line)
				yield (cond, row["seed"]), base / f"case-{row['seed']}", row


def requests(case: Path) -> list:
	path = case / "policy_inputs.json.gz"
	if not path.is_file():
		return []
	with gzip.open(path, "rt", encoding="utf-8") as fh:
		return json.load(fh)


def first_lift_rows(row: dict) -> int:
	first = row.get("first") or {}
	start, stop = first.get("lift_start"), first.get("lift_end")
	if start is None or stop is None or first.get("fallback"):
		return 0
	return max(0, min(20, stop - start))


def outcome(row: dict) -> str:
	first = row.get("first") or {}
	return "stable" if first.get("stable") else row.get("prefix_error") or first.get("error") or "undetected"


def repeated_baseline(before: Path, after: Path, *, first_seed: int, n: int) -> dict:
	old = {key: (case, row) for key, case, row in trials(before)}
	new = {key: (case, row) for key, case, row in trials(after)}
	keys = {(c, s) for c in ("static", "bias", "shift") for s in range(first_seed, first_seed + n)}
	if not keys <= old.keys() or not keys <= new.keys():
		raise ValueError("A/A results do not contain the expected repeated seed grid")
	outcome_diffs, timing_diffs, fallback_diffs = [], [], []
	squared, jaw_squared, elements = 0.0, 0.0, 0
	max_command_rad = 0.0
	for key in sorted(keys):
		a, ra = old[key]
		b, rb = new[key]
		if ra.get("crash") or rb.get("crash"):
			raise ValueError(f"unresolved A/A crash on {key}")
		if outcome(ra) != outcome(rb):
			outcome_diffs.append({"key": key, "first": outcome(ra), "second": outcome(rb)})
		if (ra.get("first") or {}).get("fallback") != (rb.get("first") or {}).get("fallback"):
			fallback_diffs.append(key)
		stages = []
		for case in (a, b):
			events = [json.loads(line) for line in (case / "events.jsonl").read_text(encoding="utf-8").splitlines()]
			grasp = next((e for e in events if e.get("kind") == "segment" and e.get("segment_kind") == "grasp"), None)
			lift = next((e for e in events if e.get("kind") == "segment" and e.get("segment_kind") == "lift"), None)
			end = next((e for e in events if e.get("kind") == "segment_end" and e.get("segment_kind") == "lift"), None)
			stages.append(tuple(e["frame"] if e else None for e in (grasp, lift, end)))
		first_a, first_b = ra.get("first") or {}, rb.get("first") or {}
		if stages[0] != stages[1] or first_a.get("handoff_frames") != first_b.get("handoff_frames"):
			timing_diffs.append(
				{
					"key": key,
					"first": stages[0],
					"second": stages[1],
					"handoff": [first_a.get("handoff_frames"), first_b.get("handoff_frames")],
				}
			)
		if not all(lift is not None and end is not None for _, lift, end in stages):
			continue
		k = min(20, *(end - lift for _, lift, end in stages))
		if k <= 0 or first_a.get("fallback") or first_b.get("fallback"):
			continue
		with np.load(a / "branch-0" / "actions.npz") as pa, np.load(b / "branch-0" / "actions.npz") as pb:
			i, j = stages[0][1], stages[1][1]
			diff = pa["action_f64"][i : i + k] - pb["action_f64"][j : j + k]
		squared += float(np.square(diff[:, :5]).sum())
		jaw_squared += float(np.square(diff[:, 5]).sum())
		elements += k
		max_command_rad = max(max_command_rad, float(np.max(np.abs(diff[:, :5]))))
	if not elements:
		raise ValueError("no aligned A/A executed lift frames")
	return {
		"n": len(keys),
		"outcome_diffs": outcome_diffs,
		"timing_diffs": timing_diffs,
		"fallback_diffs": fallback_diffs,
		"aligned_lift_frames": elements,
		"rms_rad": (squared / (elements * 5)) ** 0.5,
		"gripper_rms_rad": (jaw_squared / elements) ** 0.5,
		"max_command_rad": max_command_rad,
	}


def fixed_inputs(root: Path, ckpt: Path) -> dict:
	from eval_closed_loop import managed_policy_server

	by_condition: dict[str, dict[str, float]] = {}
	by_outcome: dict[str, int] = {}
	skipped: dict[str, int] = {}
	with managed_policy_server(ckpt=ckpt, precision="fp32") as url, RemoteChunkPredictor(url, timeout_s=60.0) as remote:
		for (cond, seed), case, row in trials(root):
			n = first_lift_rows(row)
			kind = outcome(row)
			if not n:
				skipped[kind] = skipped.get(kind, 0) + 1
				continue
			lift = next(
				(r for r in requests(case) if r["input"]["task"]["kind"] == "lift" and not r["input"]["segment_frame"]),
				None,
			)
			if lift is None:
				raise ValueError(f"missing executed lift input for {cond}/{seed}")
			y = remote._request_json("POST", "/predict", lift["input"])
			ra, ca = np.asarray(lift["actions"], dtype=np.float64), np.asarray(y["actions"], dtype=np.float64)
			if ra.shape != ca.shape or len(ca) < n:
				raise ValueError(f"incompatible action horizon for {cond}/{seed}")
			err = ca[:n] - ra[:n]
			t = by_condition.setdefault(cond, {"cases": 0, "frames": 0, "arm_sse": 0.0, "gripper_sse": 0.0})
			t["cases"] += 1
			t["frames"] += n
			t["arm_sse"] += float(np.square(err[:, :5]).sum())
			t["gripper_sse"] += float(np.square(err[:, 5]).sum())
			by_outcome[kind] = by_outcome.get(kind, 0) + 1
	frames = sum(t["frames"] for t in by_condition.values())
	if not frames:
		raise ValueError("fixed-input cohort contains no executed lift frames")
	for t in by_condition.values():
		t["rms_rad"] = (t["arm_sse"] / (5 * t["frames"])) ** 0.5
		t["gripper_rms_rad"] = (t["gripper_sse"] / t["frames"]) ** 0.5
	return {
		"rms_rad": (sum(t["arm_sse"] for t in by_condition.values()) / (5 * frames)) ** 0.5,
		"gripper_rms_rad": (sum(t["gripper_sse"] for t in by_condition.values()) / frames) ** 0.5,
		"by_condition": by_condition,
		"by_outcome": by_outcome,
		"skipped": skipped,
	}


def main() -> None:
	p = argparse.ArgumentParser(description=__doc__)
	sub = p.add_subparsers(dest="mode", required=True)
	aa = sub.add_parser("aa")
	aa.add_argument("--before", type=Path, required=True)
	aa.add_argument("--after", type=Path, required=True)
	aa.add_argument("--first-seed", type=int, default=9740001)
	aa.add_argument("--n", type=int, default=40)
	replay = sub.add_parser("replay")
	replay.add_argument("--reference", type=Path, required=True)
	replay.add_argument("--ckpt", type=Path, required=True)
	for parser in (aa, replay):
		parser.add_argument("--out", type=Path, required=True)
	a = p.parse_args()
	result = (
		repeated_baseline(a.before, a.after, first_seed=a.first_seed, n=a.n)
		if a.mode == "aa"
		else fixed_inputs(a.reference, a.ckpt)
	)
	a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
	print(json.dumps(result), flush=True)


if __name__ == "__main__":
	main()
