"""M2a tables: per condition x arm success / hand-off time, paired comparisons, and the four moments of each shift trial.

Reads ``<root>/<condition>/<arm>/results.jsonl`` (scripts/vla/m2a_perturb.py). Writes ``per_layout.csv`` (one row per
seed x condition, every arm's stable hand-off, failure and hand-off frame), ``summary.json`` and ``moments.csv`` (shift
condition: per trial the shift frame, the first observation that could see the moved brick, the first executed action
based on it, the first jaw-brick contact, whether that action came before contact, the TCP motion along the shift
direction between the shift and the close command, and how far the brick was pushed before the close).

	python scripts/vla/analyze_m2a.py F:/scratch/speedacc/m2a60 --out results/act_grasp_speedacc_2026-11-29/m2a
"""

from __future__ import annotations

import argparse
import csv
import json
from math import comb
from pathlib import Path

import numpy as np

W2A_LATENCY_FRAMES = 3  # agent/grasp_loop.GraspLoop latency_s 0.10 at 30 Hz


def mcnemar(w: int, l: int) -> float:
	n = w + l
	return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(w, l) + 1)) / 2**n)


def ok(r: dict) -> bool:
	return bool((r.get("handoff") or {}).get("stable_handoff"))


def failure(r: dict) -> str:
	if ok(r):
		return ""
	h = r.get("handoff") or {}
	return str(r.get("error") or r.get("aborted") or ("false_held" if h.get("false_held") else "no_handoff"))[:60]


def moments(r: dict) -> dict | None:
	sh = r.get("shift") or {}
	h = r.get("handoff") or {}
	fire = sh.get("fire_frame")
	g0 = h.get("grasp_start")
	if fire is None or g0 is None:
		return None
	arm = r["arm"]
	seen = act = None
	if r.get("chunks") is not None:  # ACT: the first query after the shift (images rendered at that frame)
		q = next((c for c in r["chunks"] if c["frame"] >= fire), None)
		if q is not None:
			seen = q["frame"]
			# sync client: the chunk's first action runs at the query frame; a frozen arm queries a stale image
			act = None if arm.startswith("frozen") else seen
			vis = (q.get("wrist") or {}).get("in_view")
		else:
			vis = None
	else:
		fx = next((w for w in (r.get("wrist_fixes") or []) if w["frame"] >= fire), None)
		vis = None if fx is None else fx.get("found")
		if fx is not None:
			seen = fx["frame"]
			if fx.get("accepted"):
				act = seen + (W2A_LATENCY_FRAMES if arm == "w2a" else 1)
	contact = None if h.get("first_contact") is None else g0 + h["first_contact"]
	close = None if h.get("first_close_cmd") is None else g0 + h["first_close_cmd"]
	track = {row[0]: row for row in r.get("track") or []}
	u = np.asarray((r.get("plan") or {}).get("offset_mm") or [0, 0], dtype=np.float64)
	u = u / max(np.linalg.norm(u), 1e-9)
	along = pushed = None
	if fire in track and close is not None and close in track:
		t0, t1 = np.array(track[fire][2:4]), np.array(track[close][2:4])
		along = round(float((t1 - t0) @ u) * 1000, 2)
		settle = track.get(fire + 10)
		if settle is not None and close > fire + 10:
			pushed = round(float(np.linalg.norm(np.array(track[close][5:7]) - np.array(settle[5:7]))) * 1000, 2)
	end = contact if contact is not None else close
	return {
		"seed": r["case"][0],
		"arm": arm,
		"success": int(ok(r)),
		"failure": failure(r),
		"shift_mm": sh.get("actual_norm_mm"),
		"fire": fire - g0,
		"seen": None if seen is None else seen - g0,
		"visible": vis,
		"act": None if act is None else act - g0,
		"close": None if close is None else close - g0,
		"contact": None if contact is None else contact - g0,
		"age_at_act": None if act is None else act - fire,
		"act_before_contact": None if act is None or end is None else int(act < end),
		"tcp_along_shift_mm": along,
		"brick_pushed_mm": pushed,
	}


def main(argv: list[str] | None = None) -> int:
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("root", type=Path)
	ap.add_argument("--out", type=Path, required=True)
	ap.add_argument("--ref", default="open")
	a = ap.parse_args(argv)
	data: dict[str, dict[str, dict[int, dict]]] = {}
	for f in sorted(a.root.glob("*/*/results.jsonl")):
		cond, arm = f.parent.parent.name, f.parent.name
		rows = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
		for r in rows:
			r["arm"] = arm  # the directory name: keeps the -nr10 runs apart
		data.setdefault(cond, {})[arm] = {int(r["case"][0]): r for r in rows}
	a.out.mkdir(parents=True, exist_ok=True)
	summary: dict = {}
	table = []
	for cond, arms in data.items():
		summary[cond] = {}
		ref = arms.get(a.ref)
		for arm, rows in arms.items():
			t = sorted(r["handoff"]["handoff"] for r in rows.values() if ok(r))
			fails: dict[str, int] = {}
			for r in rows.values():
				if f := failure(r):
					fails[f] = fails.get(f, 0) + 1
			s = {
				"n": len(rows),
				"stable": len(t),
				"median": None if not t else float(np.median(t)),
				"p95": None if not t else float(np.percentile(t, 95, method="lower")),
				"failures": dict(sorted(fails.items())),
			}
			for other_name, other in (
				("ref", ref),
				("live", arms.get("live")),
				("static", data.get("static", {}).get(arm)),
			):
				if other is None or other is rows:
					continue
				common = sorted(set(rows) & set(other))
				w = [x for x in common if ok(rows[x]) and not ok(other[x])]
				lo = [x for x in common if ok(other[x]) and not ok(rows[x])]
				s[f"vs_{other_name}"] = {
					"wins": len(w),
					"losses": len(lo),
					"p": mcnemar(len(w), len(lo)),
					"win_seeds": w,
					"loss_seeds": lo,
				}
			summary[cond][arm] = s
		for seed in sorted(set().union(*arms.values())):
			row = {"condition": cond, "seed": seed}
			for arm, rows in arms.items():
				r = rows.get(seed)
				if r is not None:
					row[f"{arm}_ok"] = int(ok(r))
					row[f"{arm}_failure"] = failure(r)
					row[f"{arm}_handoff"] = (r.get("handoff") or {}).get("handoff")
			table.append(row)
	keys = sorted({k for row in table for k in row}, key=lambda k: (k not in ("condition", "seed"), k))
	with (a.out / "per_layout.csv").open("w", newline="", encoding="utf-8") as fh:
		w = csv.DictWriter(fh, fieldnames=keys)
		w.writeheader()
		w.writerows(table)
	mom = [m for rows in data.get("shift", {}).values() for r in rows.values() if (m := moments(r)) is not None]
	if mom:
		with (a.out / "moments.csv").open("w", newline="", encoding="utf-8") as fh:
			w = csv.DictWriter(fh, fieldnames=list(mom[0]))
			w.writeheader()
			w.writerows(mom)
		agg = {}
		for arm in sorted({m["arm"] for m in mom}):
			ms = [m for m in mom if m["arm"] == arm]
			ages = [m["age_at_act"] for m in ms if m["age_at_act"] is not None]
			agg[arm] = {
				"n": len(ms),
				"fired": len(ms),
				"new_info_used": len(ages),
				"act_before_contact": sum(bool(m["act_before_contact"]) for m in ms),
				"age_at_act_median": None if not ages else float(np.median(ages)),
				"visible": sum(bool(m["visible"]) for m in ms),
				"tcp_along_shift_median_mm": float(
					np.median([m["tcp_along_shift_mm"] for m in ms if m["tcp_along_shift_mm"] is not None] or [np.nan])
				),
				"brick_pushed_median_mm": float(
					np.median([m["brick_pushed_mm"] for m in ms if m["brick_pushed_mm"] is not None] or [np.nan])
				),
			}
		summary["_shift_moments"] = agg
	(a.out / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
	for cond, arms in summary.items():
		if cond.startswith("_"):
			continue
		for arm, s in arms.items():
			v = s.get("vs_ref", {})
			print(
				f"{cond:7s} {arm:22s} {s['stable']:3d}/{s['n']}  med {s['median']}  vs {a.ref} +{v.get('wins', '-')} -{v.get('losses', '-')}  {s['failures']}"
			)
	print(json.dumps(summary.get("_shift_moments", {}), indent=1))
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
