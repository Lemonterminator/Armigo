"""Registered cohorts and acceptance criteria for the paired ACT lift experiment."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from ppo_followup_stats import CONDITIONS, compare, parse_trial

Key = tuple[str, int]
Rows = dict[Key, dict]

CALIBRATION_KEYS = tuple((condition, seed) for condition in CONDITIONS for seed in range(9741201, 9741241))
REPEAT_KEYS = tuple((condition, seed) for condition in CONDITIONS for seed in range(9741201, 9741205))
CONFIRMATION_KEYS = tuple((condition, seed) for condition in CONDITIONS for seed in range(9742001, 9742801))
_HISTORY_COUNTS = dict(zip(CONDITIONS, (15, 11, 13), strict=True))
_HISTORY_SEEDS = set(range(9740001, 9740401))
_SEED = 20261201
_FORK_FIELDS = ("boundary_sha256", "request_sha256", "first_reply_sha256")
_OUTCOME_FIELDS = ("prefix_error", "plan", "first", "shift", "recovery", "overall", "episode_frames", "brick_final")
_WINDOW = 24


def _stable(row: dict) -> bool:
	return bool((row.get("first") or {}).get("stable"))


def _first_outcome(row: dict) -> str:
	if _stable(row):
		return "stable"
	if row.get("prefix_error"):
		return f"prefix:{row['prefix_error']}"
	return (row.get("first") or {}).get("error") or "undetected"


def _report_key(key: Key) -> dict:
	condition, seed = key
	return {"condition": condition, "seed": seed}


def _require_exact_keys(rows: Rows, expected, label: str) -> None:
	required = set(expected)
	missing, extra = required - rows.keys(), rows.keys() - required
	if missing or extra:
		raise ValueError(f"{label} key mismatch: missing {sorted(missing)[:5]}, unexpected {sorted(extra)[:5]}")


def _require_row_identity(key: Key, row: dict, label: str) -> None:
	condition, seed = key
	if condition not in CONDITIONS or type(seed) is not int:
		raise ValueError(f"{label} has an invalid case key: {key!r}")
	if row.get("condition") != condition or row.get("seed") != seed or row.get("engine") != "mujoco":
		raise ValueError(f"{label} {key} has inconsistent condition, seed or engine")
	if row.get("crash") or row.get("trace_error"):
		raise ValueError(
			f"{label} {key} has unresolved infrastructure error: {row.get('crash') or row.get('trace_error')}"
		)


def historical_keys(root: Path) -> tuple[tuple[Key, ...], Rows]:
	"""Use the old 400-seed r1 export to select 39 lost and 39 stable cases."""
	rng = np.random.default_rng(_SEED)
	expected: Rows = {}
	for condition in CONDITIONS:
		path = root / condition / "candidate" / "results.jsonl"
		data: Rows = {}
		with path.open(encoding="utf-8") as file:
			for line in file:
				if not line.strip():
					continue
				row = json.loads(line)
				key = condition, row.get("seed")
				_require_row_identity(key, row, str(path))
				if key in data:
					raise ValueError(f"{path} duplicates {key}")
				data[key] = row
		_require_exact_keys(data, ((condition, seed) for seed in _HISTORY_SEEDS), str(path))
		lost = sorted(key for key, row in data.items() if _first_outcome(row) == "BRICK_LOST")
		stable = sorted(key for key, row in data.items() if _stable(row))
		if len(lost) != _HISTORY_COUNTS[condition]:
			raise ValueError(f"{path} has {len(lost)} lost cases, expected {_HISTORY_COUNTS[condition]}")
		successes = [stable[i] for i in rng.choice(len(stable), size=len(lost), replace=False)]
		expected.update({key: data[key] for key in sorted(lost + successes)})
	return tuple(expected), expected


def _fork(row: dict) -> dict | None:
	return row.get("lift_pair")


def _digest(fork: dict, field: str, label: str) -> str:
	value = fork.get(field)
	if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
		raise ValueError(f"{label} lacks a valid {field}")
	return value


def _number(value: object, label: str, *, nonnegative: bool = False) -> float:
	if type(value) not in (int, float) or not math.isfinite(value) or (nonnegative and value < 0):
		raise ValueError(f"{label} has invalid measurement {value!r}")
	return float(value)


def _peak(fork: dict, field: str, label: str) -> float | None:
	value = fork.get(field)
	return None if value is None else _number(value, f"{label} {field}", nonnegative=True)


def _validated_fork(key: Key, row: dict, label: str) -> dict | None:
	_require_row_identity(key, row, label)
	if type(row.get("lift_collision")) is not bool:
		raise ValueError(f"{label} {key} lacks a first-attempt collision verdict")
	fork = _fork(row)
	if fork is None:
		return None
	tag = f"{label} {key}"
	if not isinstance(fork, dict) or not isinstance(fork.get("status"), str) or not fork["status"]:
		raise ValueError(f"{tag} has invalid lift metadata")
	for field in (*_FORK_FIELDS, "tape_sha256"):
		_digest(fork, field, tag)
	if not isinstance(fork.get("prefilter_q5"), list):
		raise TypeError(f"{tag} lacks executed prefilter q5")
	for field in ("prefilter_q5", "filtered_q5"):
		if field not in fork:
			continue
		values = fork[field]
		if not isinstance(values, list) or len(values) != len(fork["prefilter_q5"]):
			raise ValueError(f"{tag} has inconsistent executed {field}")
		for value in values:
			_number(value, f"{tag} {field}")
	for field in ("command_peak", "actual_peak"):
		_peak(fork, field, tag)
	return fork


def _unchanged(key: Key, a: dict, b: dict) -> None:
	for field in (*_OUTCOME_FIELDS, "lift_collision"):
		if a.get(field) != b.get(field):
			raise ValueError(f"{key} deterministic execution differs in {field}")


def assert_paired(a_rows: Rows, b_rows: Rows) -> None:
	"""Prove the two runs started their intervention from the same boundary."""
	if not a_rows:
		raise ValueError("the pairing cohort is empty")
	_require_exact_keys(b_rows, a_rows, "B")
	for key, a in a_rows.items():
		b = b_rows[key]
		af, bf = _validated_fork(key, a, "A"), _validated_fork(key, b, "B")
		if a.get("plan") != b.get("plan"):
			raise ValueError(f"{key} disturbance plans differ")
		if af is None and bf is None:
			_unchanged(key, a, b)
			continue
		if af is None or bf is None:
			raise ValueError(f"{key} reached the fork in only one arm")
		for field in _FORK_FIELDS:
			if af[field] != bf[field]:
				raise ValueError(f"{key} paired lift differs in {field}")
		common = min(_WINDOW, len(af["prefilter_q5"]), len(bf["prefilter_q5"]))
		for field in ("prefilter_q5", "filtered_q5"):
			if field not in af or field not in bf:
				continue
			a_gripper = np.asarray(af[field][:common], dtype=np.float64).tobytes()
			b_gripper = np.asarray(bf[field][:common], dtype=np.float64).tobytes()
			if a_gripper != b_gripper:
				raise ValueError(f"{key} paired gripper targets differ in {field} over {common} executed frames")


def assert_repeat(a_rows: Rows, aa_rows: Rows) -> None:
	"""Compare exact A/A runs on an explicitly selected subset of A."""
	if not aa_rows or not aa_rows.keys() <= a_rows.keys():
		raise ValueError("A/A contains no cases or includes cases absent from A")
	subset = {key: a_rows[key] for key in aa_rows}
	assert_paired(subset, aa_rows)
	for key, a in subset.items():
		b = aa_rows[key]
		_unchanged(key, a, b)
		af, bf = _fork(a), _fork(b)
		if af is not None:
			for field in ("status", "command_peak", "actual_peak", "tape_sha256", "prefilter_q5", "filtered_q5"):
				if af.get(field) != bf.get(field):
					raise ValueError(f"{key} A/A lift differs in {field}")


def _command_peaks(rows: Rows) -> dict[Key, float]:
	peaks = {}
	for key, row in rows.items():
		fork = _validated_fork(key, row, "A")
		if fork is not None and (peak := _peak(fork, "command_peak", f"A {key}")) is not None:
			peaks[key] = peak
	return peaks


def caps(a_rows: Rows) -> tuple[float, ...]:
	"""Candidate acceleration caps in order from widest to tightest."""
	peaks = list(_command_peaks(a_rows).values())
	if not peaks:
		raise ValueError("calibration contains no measured first lift command peaks")
	candidates = np.percentile(peaks, [65, 50, 35])
	return tuple(dict.fromkeys(float(value) for value in candidates if value > 0))


def _relative_drops(a_rows: Rows, b_rows: Rows, keys) -> list[float]:
	drops = []
	for key in keys:
		af, bf = _fork(a_rows[key]), _fork(b_rows[key])
		if af is None or bf is None or min(len(af["prefilter_q5"]), len(bf["prefilter_q5"])) < 10:
			continue
		pa, pb = _peak(af, "actual_peak", f"A {key}"), _peak(bf, "actual_peak", f"B {key}")
		if pa is not None and pa > 0 and pb is not None:
			drops.append((pa - pb) / pa)
	return drops


def _median(values: list[float]) -> float | None:
	return float(np.median(values)) if values else None


def _collisions_added(a_rows: Rows, b_rows: Rows) -> list[dict]:
	added = []
	for key in sorted(a_rows):
		af, bf = _fork(a_rows[key]) or {}, _fork(b_rows[key]) or {}
		ach = set(af.get("collision_channels", ["unspecified"] if a_rows[key]["lift_collision"] else []))
		bch = set(bf.get("collision_channels", ["unspecified"] if b_rows[key]["lift_collision"] else []))
		if bch - ach:
			added.append({**_report_key(key), "channels": sorted(bch - ach)})
	return added


def _at_equal_height(a_rows: Rows, b_rows: Rows) -> dict:
	result = {}
	for height in ("5", "10", "20", "30"):
		a = [((_fork(row) or {}).get("height_crossings") or {}).get(height) for row in a_rows.values()]
		b = [((_fork(b_rows[key]) or {}).get("height_crossings") or {}).get(height) for key in a_rows]
		common = [(x, y) for x, y in zip(a, b, strict=True) if x is not None and y is not None]
		result[height] = {
			"a_reached": sum(x is not None for x in a),
			"b_reached": sum(y is not None for y in b),
			"both_reached": len(common),
			"a_only_dual_contact": sum(x["min_pinch_n"] > 0.02 >= y["min_pinch_n"] for x, y in common),
			"b_only_dual_contact": sum(y["min_pinch_n"] > 0.02 >= x["min_pinch_n"] for x, y in common),
			"median_pinch_change_n": _median([y["min_pinch_n"] - x["min_pinch_n"] for x, y in common]),
			"median_slip_change_mm": _median([y["slip_mm"] - x["slip_mm"] for x, y in common]),
		}
	return result


def _diagnostics(a_rows: Rows, b_rows: Rows) -> dict:
	status = Counter(((_fork(row) or {}).get("status") or "no_fork") for row in b_rows.values())
	applied = [key for key, row in b_rows.items() if (_fork(row) or {}).get("status") == "applied"]
	drops = _relative_drops(a_rows, b_rows, applied)
	return {
		"pairs": len(a_rows),
		"forks": sum(_fork(row) is not None for row in a_rows.values()),
		"intervention_status": dict(status),
		"new_collisions": _collisions_added(a_rows, b_rows),
		"applied_count": len(applied),
		"applied_common_10": len(drops),
		"applied_actual_peak_median_relative_drop": _median(drops),
		"same_height_above_start_mm": _at_equal_height(a_rows, b_rows),
	}


def evaluate_calibration(a_rows: Rows, b_rows: Rows) -> dict:
	assert_paired(a_rows, b_rows)
	result = _diagnostics(a_rows, b_rows)
	status = result["intervention_status"]
	precheck = status.get("applied", 0) + status.get("within_cap", 0)
	proportion = precheck / max(1, result["forks"])
	peaks = _command_peaks(a_rows)
	by_peak = sorted(peaks, key=lambda key: (-peaks[key], key))
	high = by_peak[: (len(by_peak) + 1) // 2]
	drops = _relative_drops(a_rows, b_rows, high)
	coverage = len(drops) / max(1, len(high))
	median = _median(drops)
	gates = {
		"precheck_at_least_80pct_of_forks": proportion >= 0.8,
		"upper_half_coverage_at_least_90pct": coverage >= 0.9,
		"upper_half_actual_peak_drop_at_least_15pct": median is not None and median >= 0.15,
		"no_new_collision": not result["new_collisions"],
	}
	return {
		**result,
		"gates": gates,
		"eligible": all(gates.values()),
		"precheck_passes": precheck,
		"precheck_proportion": proportion,
		"upper_half_pairs": len(high),
		"upper_half_common_10": len(drops),
		"upper_half_coverage": coverage,
		"upper_half_median_relative_drop": median,
	}


def evaluate_history(a_rows: Rows, b_rows: Rows, expected: Rows) -> dict:
	_require_exact_keys(a_rows, expected, "historical A")
	assert_paired(a_rows, b_rows)
	result = _diagnostics(a_rows, b_rows)
	lost = [key for key, row in expected.items() if _first_outcome(row) == "BRICK_LOST"]
	stable = [key for key, row in expected.items() if _stable(row)]
	if len(lost) != 39 or len(stable) != 39 or len(expected) != 78:
		raise ValueError("historical gate requires the preregistered 39 dropped and 39 stable cases")
	mismatches = [
		{**_report_key(key), "historic": _first_outcome(prior), "A": _first_outcome(a_rows[key])}
		for key, prior in expected.items()
		if _first_outcome(prior) != _first_outcome(a_rows[key])
	]
	rescues = [_report_key(key) for key in lost if _first_outcome(a_rows[key]) == "BRICK_LOST" and _stable(b_rows[key])]
	regressions = [_report_key(key) for key in stable if _stable(a_rows[key]) and not _stable(b_rows[key])]
	drop = result["applied_actual_peak_median_relative_drop"]
	gates = {
		"A_reproduces_historical_outcomes": not mismatches,
		"at_least_12_stable_rescues": len(rescues) >= 12,
		"at_most_1_first_failure_regression": len(regressions) <= 1,
		"measured_peak_lower_where_applied": drop is not None and drop > 0,
		"no_new_collision": not result["new_collisions"],
	}
	return {
		**result,
		"eligible": all(gates.values()),
		"gates": gates,
		"baseline_mismatches": mismatches,
		"rescues": rescues,
		"regressions": regressions,
	}


def _offset_strata(a_rows: Rows, b_rows: Rows) -> dict[str, dict]:
	counts: dict[str, Counter] = {}
	for key, a in a_rows.items():
		centring = (a.get("first") or {}).get("centering") or {}
		offset = centring.get("eff_offset_mm")
		stratum = "missing" if offset is None else ("at_most_5mm" if offset <= 5 else "above_5mm")
		state = counts.setdefault(stratum, Counter())
		state["pairs"] += 1
		state["B_only_stable"] += int(_stable(b_rows[key]) and not _stable(a))
		state["A_only_stable"] += int(_stable(a) and not _stable(b_rows[key]))
	return {key: dict(value) for key, value in counts.items()}


def evaluate_confirmation(a_rows: Rows, b_rows: Rows) -> dict:
	_require_exact_keys(a_rows, CONFIRMATION_KEYS, "confirmation A")
	assert_paired(a_rows, b_rows)
	seeds = sorted({seed for _, seed in CONFIRMATION_KEYS})

	def parsed(rows: Rows, label: str) -> list[list]:
		return [
			[parse_trial(rows[condition, seed], f"{label} {condition}/{seed}") for seed in seeds]
			for condition in CONDITIONS
		]

	stats = compare(parsed(b_rows, "B"), parsed(a_rows, "A"), "seal")
	stats["phase"] = "lift_confirmation"
	primary = stats["aggregate"]["first"]
	stats["gates"]["first_net_gain_at_least_1pt"] = primary["diff"] >= 0.01
	stats["eligible"] = all(stats["gates"].values())
	stats["finding"] = (
		"eligible"
		if stats["eligible"]
		else ("target_gain_excluded" if primary["upper_1s95"] < 0.01 else "inconclusive_or_guard_failed")
	)
	stats["lift_diagnostics"] = _diagnostics(a_rows, b_rows)
	stats["lift_diagnostics"]["collision_review_required"] = bool(stats["lift_diagnostics"]["new_collisions"])
	stats["offset_strata"] = _offset_strata(a_rows, b_rows)
	return stats
