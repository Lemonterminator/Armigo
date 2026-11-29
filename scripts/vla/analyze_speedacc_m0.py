"""M0 tables: per-layout results, hand-off timing, the time decomposition and the Gate 0 verdict.

``ARM=DIR`` pairs name eval_act_grasp arm directories (results.jsonl inside). The first is the reference. Writes
``per_layout.csv`` (one row per seed, every arm's success flags, failure and event frames), ``summary.json`` (per arm:
legacy lifted, first stable hand-off, median / P95 hand-off of successes, within-5-s share, the phase decomposition and
paired wins / losses vs the reference) and ``gate0.json``.

	python scripts/vla/analyze_speedacc_m0.py --out results/act_grasp_speedacc_2026-11-29/m0 \\
		script=F:/scratch/speedacc/m0_g0_200/scripted/scripted-vote-alarm r1_legacy=... [--history ARM=DIR ...]
"""

from __future__ import annotations

import argparse
import csv
import json
from math import comb
from pathlib import Path

import numpy as np

EVENTS = (
	"first_reach",
	"first_close_cmd",
	"first_contact",
	"grip_firm",
	"model_done",
	"lift_start",
	"lift_end",
	"handoff",
)
# Phases between consecutive events (frames): what got shorter, the motion or the waiting.
PHASES = (
	("approach", None, "first_reach"),  # grasp start -> jaws at grasp height
	("pre_close_wait", "first_reach", "first_close_cmd"),
	("close_to_grip", "first_close_cmd", "grip_firm"),
	("grip_to_lift", "grip_firm", "lift_start"),  # waiting for the end head / clamp wait
	("lift", "lift_start", "lift_end"),
	("verify", "lift_end", "handoff"),
)
GATE0_MIN_STABLE, GATE0_MAX_MEDIAN, N_GATE = 196, 115, 200


def load(d: Path) -> dict[int, dict]:
	rows = [json.loads(x) for x in (d / "results.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
	return {int(r["case"][0]): r for r in rows}


def mcnemar(w: int, l: int) -> float:
	n = w + l
	return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(w, l) + 1)) / 2**n)


def pct(v, q):
	return None if not v else float(np.percentile(v, q, method="lower"))


def failure(r: dict) -> str:
	h = r.get("handoff") or {}
	if h.get("stable_handoff"):
		return ""
	if r.get("error"):
		return str(r["error"])
	if r.get("aborted"):
		return str(r["aborted"])
	if h.get("false_held"):
		return "false_held"
	if h.get("handoff") is None:
		return "no_handoff"
	return "handoff_over_budget"


def phase_frames(h: dict) -> dict[str, int | None]:
	out = {}
	for name, a, b in PHASES:
		fa = 0 if a is None else h.get(a)
		fb = h.get(b)
		out[name] = None if fa is None or fb is None else int(fb - fa)
	return out


def arm_summary(rows: dict[int, dict], ref: dict[int, dict] | None) -> dict:
	ok = {s: r for s, r in rows.items() if (r.get("handoff") or {}).get("stable_handoff")}
	t = sorted(r["handoff"]["handoff"] for r in ok.values())
	fails: dict[str, int] = {}
	for r in rows.values():
		if f := failure(r):
			fails[f] = fails.get(f, 0) + 1
	phases = {}
	for name, _, _ in PHASES:
		v = [phase_frames(r["handoff"])[name] for r in ok.values()]
		v = [x for x in v if x is not None]
		phases[name] = {"median": pct(v, 50), "mean": None if not v else round(float(np.mean(v)), 2)}
	out = {
		"n": len(rows),
		"lifted_legacy": sum(bool(r["lifted"]) for r in rows.values()),
		"stable_handoff": len(ok),
		"false_held": sum(bool((r.get("handoff") or {}).get("false_held")) for r in rows.values()),
		"handoff_median": pct(t, 50),
		"handoff_p95": pct(t, 95),
		"within_150_of_all": sum(x <= 150 for x in t) / len(rows) if rows else None,
		"failures": dict(sorted(fails.items())),
		"phases_of_successes": phases,
		"policy_faults": sum(int(r.get("policy_faults") or 0) for r in rows.values()),
	}
	if ref is not None:
		common = sorted(set(rows) & set(ref))
		sw = lambda r: bool((r.get("handoff") or {}).get("stable_handoff"))
		wins = [s for s in common if sw(rows[s]) and not sw(ref[s])]
		losses = [s for s in common if sw(ref[s]) and not sw(rows[s])]
		both = [s for s in common if sw(rows[s]) and sw(ref[s])]
		ratio = [rows[s]["handoff"]["handoff"] / ref[s]["handoff"]["handoff"] for s in both]
		diff = [rows[s]["handoff"]["handoff"] - ref[s]["handoff"]["handoff"] for s in both]
		out["paired_vs_ref"] = {
			"wins": len(wins),
			"losses": len(losses),
			"mcnemar_p": mcnemar(len(wins), len(losses)),
			"win_seeds": wins,
			"loss_seeds": losses,
			"common_successes": len(both),
			"time_ratio_median": pct(ratio, 50),
			"time_diff_median_frames": pct(diff, 50),
			"common_p95": pct([rows[s]["handoff"]["handoff"] for s in both], 95),
			"ref_common_p95": pct([ref[s]["handoff"]["handoff"] for s in both], 95),
		}
	return out


def main(argv: list[str] | None = None) -> int:
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("arms", nargs="+", help="ARM=DIR; the first is the reference")
	ap.add_argument("--out", type=Path, required=True)
	ap.add_argument(
		"--history", action="append", default=[], help="ARM=DIR of the old run: legacy-field identity check"
	)
	ap.add_argument("--gate-arms", default=None, help="comma-separated scripted arms Gate 0 considers")
	a = ap.parse_args(argv)
	arms = {k: load(Path(v)) for k, v in (x.split("=", 1) for x in a.arms)}
	ref_name = next(iter(arms))
	a.out.mkdir(parents=True, exist_ok=True)
	seeds = sorted(set().union(*arms.values()))
	table = []
	for s in seeds:
		row: dict = {"seed": s}
		for n, rows in arms.items():
			r = rows.get(s)
			if r is None:
				continue
			h = r.get("handoff") or {}
			row[f"{n}_lifted"] = int(bool(r["lifted"]))
			row[f"{n}_stable"] = int(bool(h.get("stable_handoff")))
			row[f"{n}_failure"] = failure(r)
			for e in EVENTS:
				row[f"{n}_{e}"] = h.get(e)
		table.append(row)
	with (a.out / "per_layout.csv").open("w", newline="", encoding="utf-8") as fh:
		w = csv.DictWriter(fh, fieldnames=list(table[0]))
		w.writeheader()
		w.writerows(table)
	summary = {n: arm_summary(rows, None if n == ref_name else arms[ref_name]) for n, rows in arms.items()}
	summary["_reference"] = ref_name
	hist = {}
	for spec in a.history:
		n, d = spec.split("=", 1)
		old, new = load(Path(d)), arms[n]
		same = [
			s
			for s in new
			if s in old
			and (old[s]["lifted"], old[s].get("grasp_frames")) == (new[s]["lifted"], new[s].get("grasp_frames"))
		]
		hist[n] = {"compared": len(set(new) & set(old)), "identical_lifted_and_frames": len(same),
				   "differ": sorted(set(new) & set(old) - set(same))}  # fmt: skip
	summary["_history_check"] = hist
	(a.out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
	gate_arms = a.gate_arms.split(",") if a.gate_arms else [n for n in arms if n.startswith("script")]
	verdict = {}
	for n in gate_arms:
		s = summary[n]
		scale = s["n"] / N_GATE
		verdict[n] = {
			"stable": s["stable_handoff"],
			"median": s["handoff_median"],
			"pass": s["stable_handoff"] >= GATE0_MIN_STABLE * scale
			and (s["handoff_median"] or 1e9) <= GATE0_MAX_MEDIAN,
		}
	(a.out / "gate0.json").write_text(json.dumps(verdict, indent=1), encoding="utf-8")
	for n, s in summary.items():
		if n.startswith("_"):
			continue
		p = s.get("paired_vs_ref", {})
		print(f"{n:14s} lifted {s['lifted_legacy']:3d}  stable {s['stable_handoff']:3d}/{s['n']}  median {s['handoff_median']}"
			  f"  p95 {s['handoff_p95']}  <=150 {s['within_150_of_all']:.3f}  "
			  f"vs ref +{p.get('wins', '-')} -{p.get('losses', '-')} ratio {p.get('time_ratio_median', '-')}")  # fmt: skip
	print(json.dumps(verdict), json.dumps(hist))
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
