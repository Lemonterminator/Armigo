"""Preregistered analysis of the M3 sealed run (scripts/vla/final_m3.py; results/.../final/FREEZE.md).

Per engine x condition, candidate vs script on the same layouts:
- first stable hand-off: paired difference, Newcombe score interval; one-sided 95 % lower bound (two-sided 90 %).
  Non-inferiority: lower bound > -2 pts. Superiority (bias / shift claim): lower bound > 0.
- overall success (first grasp + one scripted recovery): the same.
- time: paired median ratio candidate / script of the first hand-off frames on layouts both succeed, layout bootstrap
  (10 000), one-sided 95 % upper bound. Speed claim: upper bound < 0.90.
- also: hand-off within 5 s (150 frames) of the grasp start /400, P95 of the common successes, exit reasons, false
  holds, policy-fault fallbacks, crashes (infrastructure, reported).

	python scripts/vla/final_stats.py F:/scratch/speedacc/final/mujoco results/act_grasp_speedacc_2026-11-29/final/mujoco
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from confirm_stats import mcnemar, newcombe_paired

Z90 = 1.6448536269514722
FIVE_S = 150


def paired(a_ok: list[bool], b_ok: list[bool]) -> dict:
	"""a = candidate, b = script."""
	n11 = sum(x and y for x, y in zip(a_ok, b_ok, strict=True))
	n10 = sum(x and not y for x, y in zip(a_ok, b_ok, strict=True))
	n01 = sum(y and not x for x, y in zip(a_ok, b_ok, strict=True))
	n00 = len(a_ok) - n11 - n10 - n01
	d, lo90, _hi90 = newcombe_paired(n11, n10, n01, n00, Z90)
	_, lo95, hi95 = newcombe_paired(n11, n10, n01, n00)
	return {
		"candidate": n11 + n10,
		"script": n11 + n01,
		"candidate_only": n10,
		"script_only": n01,
		"diff": round(d, 4),
		"lower_1s95": round(lo90, 4),
		"ci95": [round(lo95, 4), round(hi95, 4)],
		"mcnemar_p": mcnemar(n10, n01),
		"noninferior_2pt": lo90 > -0.02,
		"superior": lo90 > 0,
	}


def time_ratio(c: list, s: list, rng: np.random.Generator) -> dict | None:
	both = [(x, y) for x, y in zip(c, s, strict=True) if x is not None and y is not None and y > 0]
	if not both:
		return None
	r = np.array([x / y for x, y in both])
	boot = np.median(rng.choice(r, size=(10000, len(r)), replace=True), axis=1)
	cc, ss = np.array([x for x, _ in both]), np.array([y for _, y in both])
	return {
		"n_both": len(both),
		"median_ratio": round(float(np.median(r)), 4),
		"upper_1s95": round(float(np.quantile(boot, 0.95)), 4),
		"speed_claim": bool(np.quantile(boot, 0.95) < 0.90),
		"median_frames_candidate_script": [float(np.median(cc)), float(np.median(ss))],
		"p95_frames_candidate_script": [float(np.percentile(cc, 95)), float(np.percentile(ss, 95))],
	}


def load(raw: Path, cond: str, arm: str) -> dict[int, dict]:
	f = raw / cond / arm / "results.jsonl"
	if not f.exists():
		return {}
	return {r["seed"]: r for r in (json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip())}


def main(argv: list[str]) -> int:
	raw, res = Path(argv[0]), Path(argv[1])
	res.mkdir(parents=True, exist_ok=True)
	rng = np.random.default_rng(20261129)
	out: dict = {"protocol": json.loads((raw / "protocol.json").read_text(encoding="utf-8")), "conditions": {}}
	table = []
	for cond in ("static", "bias", "shift"):
		c, s = load(raw, cond, "candidate"), load(raw, cond, "script")
		seeds = sorted(set(c) & set(s))
		if not seeds:
			continue

		def first_ok(r):
			return bool((r.get("first") or {}).get("stable"))

		def hframes(r):
			f = r.get("first") or {}
			return f.get("handoff_frames") if f.get("stable") else None

		cs: dict = {"n": len(seeds)}
		cs["first"] = paired([first_ok(c[k]) for k in seeds], [first_ok(s[k]) for k in seeds])
		cs["overall"] = paired([bool(c[k].get("overall")) for k in seeds], [bool(s[k].get("overall")) for k in seeds])
		cs["time"] = time_ratio([hframes(c[k]) for k in seeds], [hframes(s[k]) for k in seeds], rng)
		for name, d in (("candidate", c), ("script", s)):
			rows = [d[k] for k in seeds]
			cs[name] = {
				"within_5s": sum((hframes(r) or 10**9) <= FIVE_S for r in rows),
				"exit_reasons": dict(Counter((r.get("first") or {}).get("error") for r in rows if not first_ok(r))),
				"prefix_error": sum(bool(r.get("prefix_error")) for r in rows),
				"crash": sum(bool(r.get("crash")) for r in rows),
				"undetected": sum(r.get("recovery") == "undetected" for r in rows),
				"false_held": sum(bool((r.get("first") or {}).get("false_held")) for r in rows),
				"recovered": sum(isinstance(r.get("recovery"), dict) and r["recovery"].get("stable") for r in rows),
				"recovery_runs": sum(isinstance(r.get("recovery"), dict) for r in rows),
				"fallbacks": sum(bool((r.get("first") or {}).get("fallback")) for r in rows),
				"tipped_after_first": sum(((r.get("first") or {}).get("tilt_deg") or 0) > 10 for r in rows),
			}
		out["conditions"][cond] = cs
		for k in seeds:
			table.append(
				{
					"seed": k,
					"condition": cond,
					"candidate_first": first_ok(c[k]),
					"script_first": first_ok(s[k]),
					"candidate_overall": bool(c[k].get("overall")),
					"script_overall": bool(s[k].get("overall")),
					"candidate_frames": hframes(c[k]),
					"script_frames": hframes(s[k]),
					"candidate_error": (c[k].get("first") or {}).get("error") or c[k].get("crash"),
					"script_error": (s[k].get("first") or {}).get("error") or s[k].get("crash"),
				}
			)
	(res / "stats.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
	if table:
		with (res / "per_layout.csv").open("w", newline="", encoding="utf-8") as fh:
			w = csv.DictWriter(fh, fieldnames=list(table[0]))
			w.writeheader()
			w.writerows(table)
	print(json.dumps(out["conditions"], indent=1))
	return 0


if __name__ == "__main__":
	raise SystemExit(main(sys.argv[1:]))
