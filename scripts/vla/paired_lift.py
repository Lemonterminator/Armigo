"""Run the nominal MuJoCo paired-lift smoke, calibration, historical or confirmation stage."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
	sys.path.insert(0, str(ROOT / "src"))
from digital_twin_armigo.core.local_paths import local_path

from eval_closed_loop import managed_policy_server
from paired_lift_phases import (
	CALIBRATION_KEYS,
	CONDITIONS,
	CONFIRMATION_KEYS,
	REPEAT_KEYS,
	assert_paired,
	assert_repeat,
	caps,
	evaluate_calibration,
	evaluate_confirmation,
	evaluate_history,
	historical_keys,
)
from paired_lift_trial import run_trial

R1 = local_path("scratch", "grpo/r1/iter-0060")
HISTORY = local_path("scratch", "rl/dev/r1")
SCHEMA = "paired-lift-v1"
SMOKE_KEYS = tuple((cond, seed) for cond in CONDITIONS for seed in (9740001, 9740023, 9740037, 9740067))


def write_json(path: Path, payload: dict) -> None:
	path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
	with path.open("rb") as fh:
		return hashlib.file_digest(fh, "sha256").hexdigest()


def identity(ckpt: Path) -> dict:
	names = ("model.safetensors", "normalizer.safetensors", "normalizer.json", "vla_config.json")
	code = (
		"scripts/vla/paired_lift.py",
		"scripts/vla/paired_lift_trial.py",
		"scripts/vla/paired_lift_phases.py",
		"scripts/vla/final_m3.py",
		"scripts/vla/ppo_followup_stats.py",
		"scripts/vla/eval_act_grasp.py",
		"scripts/vla/recovery_pairs.py",
		"src/digital_twin_armigo/agent/lift_reshape.py",
		"src/digital_twin_armigo/agent/student_rollout.py",
		"src/digital_twin_armigo/agent/act_grasp.py",
		"src/digital_twin_armigo/agent/handoff.py",
		"src/digital_twin_armigo/agent/twin_mujoco.py",
		"src/digital_twin_armigo/mujoco_cell/cell.py",
		"src/digital_twin_armigo/mujoco_cell/episode.py",
		"src/digital_twin_armigo/core/physics.py",
	)
	return {
		"checkpoint_sha256": {name: sha256(ckpt / name) for name in names},
		"code_sha256": {name: sha256(ROOT / name) for name in code},
	}


def required_result(path: Path, stage: str, run_id: dict) -> dict:
	result = json.loads(path.read_text(encoding="utf-8"))
	if (
		result.get("schema") != SCHEMA
		or result.get("stage") != stage
		or not result.get("eligible")
		or result.get("identity") != run_id
	):
		raise ValueError(f"{path} is not a passed {stage} result from the frozen checkpoint and code")
	cap = result.get("acceleration_cap")
	if type(cap) not in (int, float) or not 0 < cap < float("inf"):
		raise ValueError(f"{path} has no valid frozen acceleration cap")
	return result


def batch(pool, root: Path, label: str, keys, url, *, cap=None, reference=None) -> dict:
	"""Durably record every row and one linked rerun of an infrastructure crash."""
	arm = root / label
	arm.mkdir()
	if len(keys) != len(set(keys)):
		raise ValueError(f"duplicate {label} keys")
	rows = {}
	raw = arm / "results.jsonl"

	def submit(key, directory=arm):
		replay = None if reference is None else reference[key]["lift_pair"]
		return pool.submit(run_trial, key, directory, url, cap, replay)

	with raw.open("w", encoding="utf-8") as fh:
		futures = {submit(key): key for key in keys}
		for i, future in enumerate(as_completed(futures), 1):
			key = futures[future]
			row = future.result()
			fh.write(json.dumps(row, allow_nan=False) + "\n")
			fh.flush()
			rows[key] = row
			if i == len(keys) or i % 20 == 0:
				print(f"[paired-lift] {label} {i}/{len(keys)}", flush=True)
		bad = [key for key, row in rows.items() if row.get("crash") or row.get("trace_error")]
		fatal = [key for key in bad if str(rows[key].get("crash")).startswith("PairMismatch:")]
		if fatal:
			raise ValueError(f"invalid deterministic pairing in {label}: {fatal[:4]}; see {raw}")
		reruns = {submit(key, arm / "rerun"): key for key in bad}
		for future in as_completed(reruns):
			key = reruns[future]
			row = future.result()
			row["rerun_of_crash"] = rows[key].get("crash") or rows[key]["trace_error"]
			fh.write(json.dumps(row, allow_nan=False) + "\n")
			fh.flush()
			rows[key] = row
	stuck = [key for key, row in rows.items() if row.get("crash") or row.get("trace_error")]
	if stuck:
		raise ValueError(f"unresolved {label} trial failures: {stuck[:4]}; see {raw}")
	for condition in CONDITIONS:
		ordered = [rows[key] for key in sorted(keys) if key[0] == condition]
		if ordered:
			folder = arm / condition / "candidate"
			folder.mkdir(parents=True, exist_ok=True)
			(folder / "results.jsonl").write_text(
				"".join(json.dumps(row, allow_nan=False) + "\n" for row in ordered), encoding="utf-8"
			)
	return rows


def run_stage(a, run_id, prior):
	stage, root = a.stage, a.out
	if stage == "smoke":
		keys = repeat_keys = SMOKE_KEYS
	elif stage == "calibrate":
		keys, repeat_keys = CALIBRATION_KEYS, REPEAT_KEYS
	elif stage == "historical":
		keys, expected = historical_keys(a.historical_source)
	else:
		keys = CONFIRMATION_KEYS
	result = {
		"schema": SCHEMA,
		"stage": stage,
		"identity": run_id,
		"checkpoint": str(a.ckpt.resolve()),
		"n_pairs": len(keys),
		"cases": [list(k) for k in keys],
	}
	if prior is not None:
		result["upstream_result_sha256"] = sha256(a.input_result)
		result["acceleration_cap"] = prior["acceleration_cap"]
	write_json(root / "protocol.json", result)

	with (
		managed_policy_server(ckpt=a.ckpt, precision="fp32", log_dir=root / "policy") as url,
		ProcessPoolExecutor(a.workers) as pool,
	):
		baseline = batch(pool, root, "a", keys, url)
		if stage in ("smoke", "calibrate"):
			repeat = batch(pool, root, "a-repeat", repeat_keys, url)
			assert_repeat(baseline, repeat)
			result["a_a_exact_pairs"] = len(repeat)
		if stage == "smoke":
			candidate = batch(pool, root, "b", keys, url, cap=a.smoke_cap, reference=baseline)
			assert_paired(baseline, candidate)
			statuses = Counter((row["lift_pair"] or {}).get("status", "no_fork") for row in candidate.values())
			result.update(
				eligible=statuses.get("applied", 0) > 0,
				acceleration_cap=a.smoke_cap,
				intervention_status=dict(statuses),
				condition_counts={c: sum(key[0] == c for key in keys) for c in CONDITIONS},
				engineering_diagnostics=evaluate_calibration(baseline, candidate),
			)
		elif stage == "calibrate":
			result.update(eligible=False, candidates=[])
			for i, ceiling in enumerate(caps(baseline), 1):
				candidate = batch(pool, root, f"b-{i}", keys, url, cap=ceiling, reference=baseline)
				check = evaluate_calibration(baseline, candidate)
				result["candidates"].append({"acceleration_cap": ceiling, **check})
				write_json(root / "calibration-progress.json", result)
				if check["eligible"]:
					result.update(eligible=True, acceleration_cap=ceiling, gates=check["gates"])
					break
				if check["new_collisions"]:
					result["stopped_at_new_collision"] = True
					break
		else:
			candidate = batch(pool, root, "b", keys, url, cap=prior["acceleration_cap"], reference=baseline)
			if stage == "historical":
				result.update(evaluate_history(baseline, candidate, expected))
			else:
				result.update(evaluate_confirmation(baseline, candidate))
				if result["lift_diagnostics"]["collision_review_required"]:
					result.update(eligible=False, finding="collision_review_required")
	return result


def main(argv=None) -> int:
	p = argparse.ArgumentParser(description=__doc__)
	p.add_argument("--stage", required=True, choices=("smoke", "calibrate", "historical", "confirm"))
	p.add_argument("--out", required=True, type=Path)
	p.add_argument("--ckpt", type=Path, default=R1)
	p.add_argument("--workers", type=int, default=12, choices=range(1, 15), metavar="1..14")
	p.add_argument("--smoke-cap", type=float, default=1.08)
	p.add_argument("--historical-source", type=Path, default=HISTORY)
	p.add_argument("--input-result", type=Path, help="passed calibration (historical) or passed historical (confirm)")
	a = p.parse_args(argv)
	if a.out.exists():
		p.error("each run requires a fresh output directory")
	if a.stage in ("historical", "confirm") and a.input_result is None:
		p.error("historical and confirm require --input-result from the preceding passed stage")
	if a.stage in ("smoke", "calibrate") and a.input_result is not None:
		p.error("--input-result is only for historical and confirm")
	if not 0 < a.smoke_cap < float("inf"):
		p.error("--smoke-cap must be finite and positive")
	os.environ.setdefault("OMP_NUM_THREADS", "1")
	run_id = identity(a.ckpt)
	prior = (
		None
		if a.input_result is None
		else required_result(a.input_result, "calibrate" if a.stage == "historical" else "historical", run_id)
	)
	a.out.mkdir(parents=True)
	result = run_stage(a, run_id, prior)
	write_json(a.out / "result.json", result)
	print(json.dumps({key: result.get(key) for key in ("stage", "eligible", "acceleration_cap", "gates")}), flush=True)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
