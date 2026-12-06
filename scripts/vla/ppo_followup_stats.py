"""Paired seed-cluster analysis for the ACT grasp PPO follow-up.

For pilot, evaluate only the closed-loop regression gates. The trainer and
fixed-input diagnostics supply the update-KL and action-displacement gates.
For dev or seal, evaluate the corresponding frozen M3 acceptance rules per
engine, with no cross-engine pooling.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from final_stats import FIVE_S, paired

CONDITIONS = ("static", "bias", "shift")
WEIGHTS = np.array([4, 3, 3])
N_BOOT = 10_000
BOOT_SEED = 20261201
TARGET_GAIN = 0.02


@dataclass(frozen=True)
class Trial:
	failure: str | None
	handoff_frames: int | None
	elapsed_success_frames: int | None
	retry_attempted: bool = False
	false_hold: bool = False
	tipped: bool = False
	pushed: bool = False
	fallback: bool = False
	policy_faults: int = 0
	rerun: bool = False

	@property
	def severe(self) -> bool:
		return self.false_hold or self.tipped or self.pushed


def _frame(value: object, label: str, *, minimum: int = 0) -> int:
	if type(value) is not int or value < minimum:
		raise ValueError(f"{label} must be an integer >= {minimum}, got {value!r}")
	return value


def _measurement(row: dict, key: str, label: str) -> float:
	value = row.get(key)
	if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
		raise ValueError(f"{label} is missing a finite nonnegative {key}: {value!r}")
	return float(value)


def parse_trial(row: dict, label: str) -> Trial:
	if row.get("crash"):
		raise ValueError(f"{label} has an unresolved crash: {row['crash']}")
	rerun = bool(row.get("rerun_of_crash"))
	prefix_error = row.get("prefix_error")
	if prefix_error:
		if row.get("first") is not None or row.get("overall") not in (None, False):
			raise ValueError(f"{label} has inconsistent prefix failure and grasp outcome")
		return Trial(f"prefix:{prefix_error}", None, None, rerun=rerun)
	first = row.get("first")
	if not isinstance(first, dict) or type(first.get("stable")) is not bool:
		raise ValueError(f"{label} is missing a first-hand-off outcome")
	policy_faults = _frame(first.get("policy_faults", 0), f"{label} policy faults")
	recovery = row.get("recovery")
	if type(row.get("overall")) is not bool:
		raise ValueError(f"{label} is missing the overall outcome")

	if first["stable"]:
		if recovery is not None or not row["overall"] or first.get("false_held"):
			raise ValueError(f"{label} has an inconsistent successful first hand-off")
		frames = _frame(first.get("handoff_frames"), f"{label} hand-off frames", minimum=1)
		return Trial(
			None, frames, frames, fallback=bool(first.get("fallback")), policy_faults=policy_faults, rerun=rerun
		)

	if type(first.get("false_held")) is not bool:
		raise ValueError(f"{label} is missing first.false_held")
	error = first.get("error")
	retry_attempted = isinstance(recovery, dict)
	if retry_attempted:
		if type(recovery.get("stable")) is not bool or not error:
			raise ValueError(f"{label} has an inconsistent scripted retry")
		recovered = recovery["stable"]
	else:
		if error or recovery != "undetected":
			raise ValueError(f"{label} has an inconsistent missed retry")
		recovered = False
	if row["overall"] != recovered:
		raise ValueError(f"{label} has an inconsistent overall outcome")
	elapsed = None
	if recovered:
		start = first.get("grasp_start")
		if start is None:
			start = first.get("attempt_start_frame")
		start = _frame(start, f"{label} grasp start")
		end = _frame(first.get("end_frame"), f"{label} first-attempt end", minimum=start)
		retry = _frame(recovery.get("frames_from_failure"), f"{label} frames from failure", minimum=1)
		elapsed = end - start + retry

	return Trial(
		error or "undetected",
		None,
		elapsed,
		retry_attempted=retry_attempted,
		false_hold=first["false_held"] or not error,
		tipped=_measurement(first, "tilt_deg", label) > 10.0,
		pushed=_measurement(first, "moved_mm", label) > 20.0,
		fallback=bool(first.get("fallback")),
		policy_faults=policy_faults,
		rerun=rerun,
	)


def load_grid(root: Path, seeds: list[int]) -> tuple[dict, list[list[Trial]]]:
	manifest_path = root / "protocol.json"
	manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
	if manifest.get("seeds") != [seeds[0], seeds[-1], len(seeds)]:
		raise ValueError(f"{manifest_path} does not match the requested seed block")
	if sorted(manifest.get("conditions", [])) != sorted(CONDITIONS):
		raise ValueError(f"{manifest_path} does not contain all three conditions exactly once")
	if manifest.get("arms") != ["candidate"]:
		raise ValueError(f"{manifest_path} must contain exactly the candidate arm")
	if manifest.get("engine") not in ("mujoco", "isaac"):
		raise ValueError(f"{manifest_path} has an unrecognized engine")
	expected = set(seeds)
	result = []
	for condition in CONDITIONS:
		path = root / condition / "candidate" / "results.jsonl"
		keyed: dict[int, Trial] = {}
		for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
			if not line.strip():
				continue
			row = json.loads(line)
			label = f"{path}:{lineno}"
			seed = row.get("seed")
			if type(seed) is not int or seed not in expected:
				raise ValueError(f"{label} has unexpected seed {seed!r}")
			if seed in keyed:
				raise ValueError(f"{label} duplicates seed {seed}")
			for key, value in (("engine", manifest["engine"]), ("condition", condition), ("arm", "candidate")):
				if row.get(key) != value:
					raise ValueError(f"{label} {key} {row.get(key)!r} differs from {value!r}")
			plan = row.get("plan")
			if plan is not None and (plan.get("seed") != seed or plan.get("condition") != condition):
				raise ValueError(f"{label} has an inconsistent perturbation plan")
			keyed[seed] = parse_trial(row, label)
		missing = expected - keyed.keys()
		if missing:
			raise ValueError(f"{path} lacks {len(missing)} seeds, beginning with {sorted(missing)[:6]}")
		result.append([keyed[seed] for seed in seeds])
	return manifest, result


def _count_stats(candidate: list[bool], reference: list[bool]) -> dict:
	summary = paired(candidate, reference)
	summary["reference"] = summary.pop("script")
	summary["reference_only"] = summary.pop("script_only")
	return summary


def _frames_summary(values: list[int]) -> dict:
	return {
		"n": len(values),
		"median": float(np.median(values)) if values else None,
		"p95": float(np.percentile(values, 95)) if values else None,
	}


def _per_arm(trials: list[Trial]) -> dict:
	return {
		"within_150_frames": sum(t.handoff_frames is not None and t.handoff_frames <= FIVE_S for t in trials),
		"elapsed_success_frames": _frames_summary(
			[t.elapsed_success_frames for t in trials if t.elapsed_success_frames is not None]
		),
		"first_frames": _frames_summary([t.handoff_frames for t in trials if t.handoff_frames is not None]),
		"failures": dict(Counter(t.failure for t in trials if t.failure is not None)),
		"false_hold": sum(t.false_hold for t in trials),
		"tipped": sum(t.tipped for t in trials),
		"pushed": sum(t.pushed for t in trials),
		"severe": sum(t.severe for t in trials),
		"retry_attempted": sum(t.retry_attempted for t in trials),
		"retry_success": sum(t.retry_attempted and t.elapsed_success_frames is not None for t in trials),
		"fallbacks": sum(t.fallback for t in trials),
		"policy_faults": sum(t.policy_faults for t in trials),
		"resolved_crashes": sum(t.rerun for t in trials),
	}


def _weighted_summary(candidate: np.ndarray, reference: np.ndarray, draws: np.ndarray) -> dict:
	n = len(candidate)
	denominator = n * int(WEIGHTS.sum())
	candidate_sum = candidate @ WEIGHTS
	reference_sum = reference @ WEIGHTS
	delta = candidate_sum - reference_sum
	replicates = draws @ delta / denominator
	lo, hi = np.quantile(replicates, [0.05, 0.95])
	lo95, hi95 = np.quantile(replicates, [0.025, 0.975])
	return {
		"candidate_rate": float(candidate_sum.sum() / denominator),
		"reference_rate": float(reference_sum.sum() / denominator),
		"diff": float(delta.sum() / denominator),
		"lower_1s95": float(lo),
		"upper_1s95": float(hi),
		"ci95": [float(lo95), float(hi95)],
	}


def _weighted_events(candidate: list[list[Trial]], reference: list[list[Trial]], field: str) -> dict:
	n = len(candidate[0])
	c = int(WEIGHTS @ [sum(getattr(t, field) for t in group) for group in candidate])
	r = int(WEIGHTS @ [sum(getattr(t, field) for t in group) for group in reference])
	denominator = n * int(WEIGHTS.sum())
	return {"candidate_rate": c / denominator, "reference_rate": r / denominator, "diff": (c - r) / denominator}


def _median_from_sorted_cdf(ratios: np.ndarray, weights: np.ndarray) -> np.ndarray:
	cumulative = 2 * np.cumsum(weights, axis=-1)
	total = cumulative[..., [-1]] // 2
	# The midpoint agrees with the unweighted median when the common-success weights are equal.
	lower = np.argmax(cumulative >= total, axis=-1)
	upper = np.argmax(cumulative > total, axis=-1)
	medians = (ratios[lower] + ratios[upper]) * 0.5
	return np.where(total[..., 0] > 0, medians, np.nan)


def _cluster_time(candidate: np.ndarray, reference: np.ndarray, draws: np.ndarray) -> dict:
	layout, condition = np.where((candidate > 0) & (reference > 0))
	if not len(layout):
		return {"n_both": 0, "median_ratio": None, "upper_1s95": None, "empty_bootstrap_draws": len(draws)}
	ratios = candidate[layout, condition] / reference[layout, condition]
	order = np.argsort(ratios)
	ratios = ratios[order]
	layout = layout[order]
	weights = WEIGHTS[condition[order]]
	medians = np.concatenate(
		[_median_from_sorted_cdf(ratios, chunk[:, layout] * weights) for chunk in np.array_split(draws, 32)]
	)
	finite = medians[np.isfinite(medians)]
	return {
		"n_both": len(layout),
		"median_ratio": float(_median_from_sorted_cdf(ratios, weights)),
		"upper_1s95": float(np.quantile(finite, 0.95)) if len(finite) else None,
		"empty_bootstrap_draws": len(medians) - len(finite),
	}


def compare(candidate: list[list[Trial]], reference: list[list[Trial]], phase: str) -> dict:
	n = len(candidate[0])
	draws = np.random.default_rng(BOOT_SEED).multinomial(n, [1 / n] * n, size=N_BOOT)
	first_c = np.array([[t.handoff_frames or 0 for t in group] for group in candidate]).T
	first_r = np.array([[t.handoff_frames or 0 for t in group] for group in reference]).T
	overall_c = np.array([[t.elapsed_success_frames is not None for t in group] for group in candidate]).T
	overall_r = np.array([[t.elapsed_success_frames is not None for t in group] for group in reference]).T
	first = _weighted_summary(first_c > 0, first_r > 0, draws)
	overall = _weighted_summary(overall_c, overall_r, draws)
	within_150 = _weighted_summary((first_c > 0) & (first_c <= FIVE_S), (first_r > 0) & (first_r <= FIVE_S), draws)
	time = _cluster_time(first_c, first_r, draws)
	severe_c = np.array([[t.severe for t in group] for group in candidate]).T
	severe_r = np.array([[t.severe for t in group] for group in reference]).T
	severe = _weighted_summary(severe_c, severe_r, draws)

	conditions = {}
	for i, cond in enumerate(CONDITIONS):
		c, r = candidate[i], reference[i]
		common = (first_r[:, i] > 0) & (first_c[:, i] > 0)
		transitions = Counter(f"{b.failure or 'success'} → {a.failure or 'success'}" for a, b in zip(c, r, strict=True))
		conditions[cond] = {
			"first": _count_stats((first_c[:, i] > 0).tolist(), (first_r[:, i] > 0).tolist()),
			"overall": _count_stats(overall_c[:, i].tolist(), overall_r[:, i].tolist()),
			"candidate": _per_arm(c),
			"reference": _per_arm(r),
			"common_success_time": {
				"pairs": int(common.sum()),
				"candidate_frames": _frames_summary(first_c[common, i].tolist()),
				"reference_frames": _frames_summary(first_r[common, i].tolist()),
				"median_ratio": float(np.median(first_c[common, i] / first_r[common, i])) if common.any() else None,
			},
			"first_transitions_reference_to_candidate": dict(transitions),
		}

	if phase == "pilot":
		gates = {
			"first_deficit_under_4_per_condition": all(
				c["first"]["candidate"] - c["first"]["reference"] > -4 for c in conditions.values()
			),
			"severe_increase_under_3_per_condition": all(
				c["candidate"]["severe"] - c["reference"]["severe"] < 3 for c in conditions.values()
			),
		}
	else:
		gates = {
			"first_superior": first["lower_1s95"] > 0,
			"per_condition_first_noninferior_2pt": all(c["first"]["noninferior_2pt"] for c in conditions.values()),
			"overall_noninferior_1pt": overall["lower_1s95"] > -0.01,
			"severe_increase_at_most_1pt": severe["diff"] <= 0.01,
			"time_ratio_upper_at_most_1_05": (
				time["upper_1s95"] is not None and time["empty_bootstrap_draws"] == 0 and time["upper_1s95"] <= 1.05
			),
		}
		if phase == "dev":
			gates["first_net_gain_at_least_2pt"] = first["diff"] >= TARGET_GAIN
	eligible = all(gates.values())
	if phase == "dev":
		finding = (
			"eligible"
			if eligible
			else ("target_gain_excluded" if first["upper_1s95"] < TARGET_GAIN else "inconclusive_or_guard_failed")
		)
	else:
		finding = "eligible" if eligible else "guard_failed"
	return {
		"phase": phase,
		"seed_count": n,
		"weights": dict(zip(CONDITIONS, (WEIGHTS / WEIGHTS.sum()).tolist(), strict=True)),
		"bootstrap_draws": N_BOOT,
		"bootstrap_seed": BOOT_SEED,
		"eligible": eligible,
		"finding": finding,
		"gates": gates,
		"aggregate": {
			"first": first,
			"overall": overall,
			"severe": severe,
			**{name: _weighted_events(candidate, reference, name) for name in ("false_hold", "tipped", "pushed")},
			"first_within_150_frames": within_150,
			"common_success_time_ratio": time,
		},
		"conditions": conditions,
	}


def save_pairs(path: Path, seeds: list[int], candidate: list[list[Trial]], reference: list[list[Trial]]) -> None:
	fields = (
		"failure",
		"handoff_frames",
		"elapsed_success_frames",
		"retry_attempted",
		"false_hold",
		"tipped",
		"pushed",
		"severe",
		"fallback",
		"policy_faults",
		"rerun",
	)
	columns = ["seed", "condition"] + [f"{arm}_{field}" for arm in ("candidate", "reference") for field in fields]
	path.parent.mkdir(parents=True, exist_ok=True)
	with path.open("w", newline="", encoding="utf-8") as handle:
		writer = csv.writer(handle)
		writer.writerow(columns)
		for condition, cand, ref in zip(CONDITIONS, candidate, reference, strict=True):
			for seed, c, r in zip(seeds, cand, ref, strict=True):
				writer.writerow([seed, condition, *(getattr(t, field) for t in (c, r) for field in fields)])


def main(argv: list[str] | None = None) -> int:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--phase", choices=("pilot", "dev", "seal"), required=True)
	parser.add_argument("--reference", type=Path, required=True)
	parser.add_argument("--candidate", type=Path, required=True)
	parser.add_argument("--seed-start", type=int, required=True)
	parser.add_argument("--seed-count", type=int, required=True)
	parser.add_argument("--out", type=Path, required=True)
	parser.add_argument("--csv", type=Path)
	args = parser.parse_args(argv)
	if args.seed_count <= 0:
		parser.error("--seed-count must be positive")

	seeds = list(range(args.seed_start, args.seed_start + args.seed_count))
	ref_protocol, reference = load_grid(args.reference, seeds)
	cand_protocol, candidate = load_grid(args.candidate, seeds)
	for field in ("engine", "contact", "isaac_align", "open_scale", "retry", "followup_diagnostics"):
		if cand_protocol.get(field) != ref_protocol.get(field):
			raise ValueError(f"mismatched protocol field {field!r} in candidate and reference")
	summary = compare(candidate, reference, args.phase)
	summary["reference_protocol"] = ref_protocol
	summary["candidate_protocol"] = cand_protocol
	args.out.parent.mkdir(parents=True, exist_ok=True)
	args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
	if args.csv:
		save_pairs(args.csv, seeds, candidate, reference)
	print(json.dumps({"eligible": summary["eligible"], "finding": summary["finding"], "gates": summary["gates"]}))
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
