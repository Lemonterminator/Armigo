"""Statistics of the recovery pairing (scripts/vla/recovery_pairs.py; PREREG in results/.../recovery/PREREG.md).

python scripts/vla/recovery_stats.py F:/scratch/speedacc/recovery results/act_grasp_speedacc_2026-11-29/recovery
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from confirm_stats import mcnemar, newcombe_paired, wilson

CONDS = ("static", "bias", "shift")


def _arm(r: dict, arm: str, mode: str) -> dict | None:
	return next((x for x in r.get("arms") or [] if x["arm"] == arm and x["bias_mode"] == mode), None)


def pairs(rows: list[dict], cond: str, mode: str) -> list[tuple[int, bool, bool, dict | None, dict | None]]:
	"""(seed, script ok, act ok, script row, act row) for every failed first attempt (undetected: both False)."""
	out = []
	for r in rows:
		if r.get("recovery") is None:
			continue
		s, a = _arm(r, "script", mode), _arm(r, "act", mode)
		out.append((r["seed"], bool(s and s["stable"]), bool(a and a["stable"]), s, a))
	return out


def compare(ps) -> dict:
	a = sum(s and t for _, s, t, *_ in ps)
	b = sum(t and not s for _, s, t, *_ in ps)  # act only
	c = sum(s and not t for _, s, t, *_ in ps)  # script only
	d = len(ps) - a - b - c
	if not ps:
		return {"n": 0}
	diff, lo, hi = newcombe_paired(a, b, c, d)
	both = [(x["frames_from_failure"], y["frames_from_failure"]) for _, s, t, x, y in ps if s and t]
	return {
		"n": len(ps),
		"script_ok": a + c,
		"act_ok": a + b,
		"act_only": b,
		"script_only": c,
		"diff_act_minus_script": round(diff, 4),
		"ci95": [round(lo, 4), round(hi, 4)],
		"mcnemar_p": mcnemar(b, c),
		"frames_median_script_act_bothok": [
			float(np.median([x for x, _ in both])),
			float(np.median([y for _, y in both])),
		]
		if both
		else None,
	}


def main(argv: list[str]) -> int:
	raw, res = Path(argv[0]), Path(argv[1])
	res.mkdir(parents=True, exist_ok=True)
	stats: dict = {"conditions": {}}
	pooled = []
	table = []
	for cond in CONDS:
		f = raw / cond / "results.jsonl"
		if not f.exists():
			continue
		rows = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
		n = len(rows)
		first = sum(bool((r.get("first") or {}).get("stable")) for r in rows)
		fails = [r for r in rows if r.get("recovery") is not None]
		cs: dict = {
			"n": n,
			"prefix_error": sum(bool(r.get("prefix_error")) for r in rows),
			"crash": sum(bool(r.get("crash")) for r in rows),
			"first_ok": first,
			"first_fail_rate_ci": [round(x, 4) for x in wilson(len(fails), n)],
			"first_fail_codes": dict(Counter((r.get("first") or {}).get("error") for r in fails)),
			"undetected": sum(r.get("recovery") == "undetected" for r in rows),
			"tilt_gt10_after_first": sum(((r.get("first") or {}).get("tilt_deg") or 0) > 10 for r in fails),
		}
		for mode in ("fresh", "persist") if cond == "bias" else ("-",):
			ps = pairs(rows, cond, mode)
			cmp = compare(ps)
			cmp["overall_script"] = first + cmp.get("script_ok", 0)
			cmp["overall_act"] = first + cmp.get("act_ok", 0)
			cmp["act_fallbacks"] = sum(bool(y and y.get("fallback")) for *_, y in ps)
			cmp["act_policy_faults"] = sum(int((y or {}).get("policy_faults") or 0) for *_, y in ps)
			cs[mode] = cmp
			if mode in ("-", "fresh"):
				pooled += ps
			for seed, s, t, x, y in ps:
				r0 = next(r for r in fails if r["seed"] == seed)
				table.append(
					{
						"seed": seed,
						"condition": cond,
						"bias_mode": mode,
						"first_error": (r0.get("first") or {}).get("error"),
						"tilt_after_first": (r0.get("first") or {}).get("tilt_deg"),
						"script_ok": s,
						"act_ok": t,
						"script_error": (x or {}).get("error"),
						"act_error": (y or {}).get("error"),
						"script_frames": (x or {}).get("frames_from_failure"),
						"act_frames": (y or {}).get("frames_from_failure"),
						"act_fallback": (y or {}).get("fallback"),
					}
				)
		stats["conditions"][cond] = cs
	stats["primary_pooled_static_biasfresh_shift"] = compare(pooled)
	(res / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
	if table:
		with (res / "per_failure.csv").open("w", newline="", encoding="utf-8") as fh:
			w = csv.DictWriter(fh, fieldnames=list(table[0]))
			w.writeheader()
			w.writerows(table)
	print(json.dumps(stats, indent=1))
	return 0


if __name__ == "__main__":
	raise SystemExit(main(sys.argv[1:]))
