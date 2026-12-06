#!/usr/bin/env python
"""Aggregate sort_eval.py summaries into one comparison table, apply a pre-registered selection rule, and run
paired per-layout bootstraps.

Usage:
  sort_compare_arms.py --arm id=path/to/eval_summary.json [--arm ...] [--rule selection_rule.json]
      [--pair a,b ...] [--out comparison.json]

Metrics per arm: dual / branch success (Wilson 95%), wrong-plate READY, collisions, drops (near/far), timeouts,
height rejects (high/low on the corrected clearance vs the protocol window), signal_moving among READY-signalled
branches, READY true clearance and vz, far-branch peak |d2 cmd| and peak TCP accel.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
	sys.path.insert(0, str(ROOT / "src"))

from digital_twin_armigo.vla.sort_carry import SORT_PLATES, paired_bootstrap_ci, wilson_ci  # noqa: E402

HEIGHT_WINDOW_MM = (14.0, 35.0)


def _q(vals: list[float]) -> dict[str, Any]:
	if not vals:
		return {"n": 0}
	a = np.asarray(vals, dtype=np.float64)
	return {
		"n": int(len(a)),
		"mean": round(float(a.mean()), 3),
		"p10": round(float(np.percentile(a, 10)), 3),
		"p50": round(float(np.percentile(a, 50)), 3),
		"p90": round(float(np.percentile(a, 90)), 3),
	}


def branch_iter(rows: list[dict[str, Any]]):
	for r in rows:
		for plate in SORT_PLATES:
			b = r[plate]
			dist = "near" if r["near_plate"] == plate else "far"
			yield r, plate, dist, b


def arm_metrics(summary: dict[str, Any]) -> dict[str, Any]:
	rows = sorted(summary["layout_rows"], key=lambda r: r["index"])
	n_l = len(rows)
	dual = [int(r["green"]["success"] and r["pink"]["success"]) for r in rows]
	n_b = 2 * n_l
	br_succ = sum(int(b["success"]) for *_, b in branch_iter(rows))
	m: dict[str, Any] = {
		"inference_variant": summary.get("inference_variant"),
		"wall_s": summary.get("wall_s"),
		"n_layouts": n_l,
		"dual_success": int(sum(dual)),
		"dual_rate": round(sum(dual) / n_l, 4),
		"dual_wilson_95": [round(x, 4) for x in wilson_ci(sum(dual), n_l)],
		"branch_success": br_succ,
		"branch_rate": round(br_succ / n_b, 4),
		"branch_wilson_95": [round(x, 4) for x in wilson_ci(br_succ, n_b)],
	}
	cnt = {k: 0 for k in ("wrong_plate", "collision", "drop", "drop_near", "drop_far", "timeout", "height_hi", "height_lo", "other_reject")}
	strata: dict[str, dict[str, int]] = {}
	sig_n = sig_moving = 0
	sig_reasons: dict[str, int] = {}
	clr_true, vz, far_d2cmd, far_tcp, all_d2cmd = [], [], [], [], []
	reject_reasons: dict[str, int] = {}
	for r, plate, dist, b in branch_iter(rows):
		key = f"{dist}_{plate}"
		s = strata.setdefault(key, {"n": 0, "success": 0, "drop": 0, "reject": 0, "timeout": 0})
		s["n"] += 1
		s["success"] += int(b["success"])
		if b.get("wrong_plate_ready"):
			cnt["wrong_plate"] += 1
		if b.get("collision_any"):
			cnt["collision"] += 1
		if b.get("brick_lost"):
			cnt["drop"] += 1
			cnt[f"drop_{dist}"] += 1
			s["drop"] += 1
		if b.get("timeout"):
			cnt["timeout"] += 1
			s["timeout"] += 1
		if b.get("ready_rejected"):
			s["reject"] += 1
			reason = str(b.get("ready_reject_reason"))
			reject_reasons[reason] = reject_reasons.get(reason, 0) + 1
			if reason == "height_out_of_range":
				corr = ((b.get("ready_eval") or {}).get("clearance_corr_m"))
				if corr is not None and corr * 1000.0 > HEIGHT_WINDOW_MM[1]:
					cnt["height_hi"] += 1
				else:
					cnt["height_lo"] += 1
			else:
				cnt["other_reject"] += 1
		if b.get("ready_signal_frame") is not None:
			sig_n += 1
			reason = str((b.get("ready_eval_at_signal") or {}).get("reason"))
			sig_reasons[reason] = sig_reasons.get(reason, 0) + 1
			if reason == "moving":
				sig_moving += 1
		ta = ((b.get("ready_eval") or {}).get("truth_audit") or {})
		if ta.get("clearance_true_m") is not None and not b.get("brick_lost"):
			clr_true.append(1000.0 * float(ta["clearance_true_m"]))
		kin = b.get("kinematics") or {}
		if b.get("ready_signal_frame") is not None and kin.get("ready_vz_mm_s") is not None:
			vz.append(float(kin["ready_vz_mm_s"]))
		if kin.get("peak_d2_cmd_l2_rad_s2") is not None:
			all_d2cmd.append(float(kin["peak_d2_cmd_l2_rad_s2"]))
			if dist == "far":
				far_d2cmd.append(float(kin["peak_d2_cmd_l2_rad_s2"]))
				far_tcp.append(float(kin["peak_d2_tcp_l2_m_s2"]))
	m.update(
		{
			"wrong_plate_ready": cnt["wrong_plate"],
			"collision_branches": cnt["collision"],
			"brick_lost": cnt["drop"],
			"drop_rate": round(cnt["drop"] / n_b, 4),
			"drop_near": cnt["drop_near"],
			"drop_far": cnt["drop_far"],
			"timeout": cnt["timeout"],
			"height_reject_high": cnt["height_hi"],
			"height_reject_low": cnt["height_lo"],
			"other_ready_rejects": cnt["other_reject"],
			"ready_reject_reasons": reject_reasons,
			"n_ready_signal": sig_n,
			"signal_moving": sig_moving,
			"signal_moving_rate": round(sig_moving / sig_n, 4) if sig_n else None,
			"signal_reasons": sig_reasons,
			"ready_true_clearance_mm": {**_q(clr_true), "pct_lt_14": round(float(np.mean(np.asarray(clr_true) < 14.0)), 4) if clr_true else None},
			"ready_vz_mm_s": _q(vz),
			"peak_d2_cmd_all_rad_s2": _q(all_d2cmd),
			"far_peak_d2_cmd_rad_s2": _q(far_d2cmd),
			"far_peak_tcp_acc_m_s2": _q(far_tcp),
			"strata": strata,
			"near_success": sum(v["success"] for k, v in strata.items() if k.startswith("near")),
			"far_success": sum(v["success"] for k, v in strata.items() if k.startswith("far")),
		}
	)
	m["_dual_vec"] = dual
	m["_branch_vec"] = [int(r[p]["success"]) for r in rows for p in SORT_PLATES]
	m["_seeds"] = [int(r["seed"]) for r in rows]
	return m


def apply_rule(arms: dict[str, dict[str, Any]], rule: dict[str, Any]) -> dict[str, Any]:
	order = [c["id"] for c in rule["candidates"] if c["id"] in arms]
	gates = {}
	for cid in order:
		a = arms[cid]
		n_b = 2 * a["n_layouts"]
		gates[cid] = {
			"collision_ok": a["collision_branches"] == 0,
			"wrong_plate_ok": a["wrong_plate_ready"] == 0,
			"drops_ok": a["brick_lost"] <= 0.02 * n_b,
		}
		gates[cid]["pass"] = all(gates[cid].values())
	passing = [c for c in order if gates[c]["pass"]]
	ranked = sorted(
		passing,
		key=lambda c: (-arms[c]["dual_success"], arms[c]["timeout"], arms[c]["signal_moving_rate"] or 0.0, order.index(c)),
	)
	return {"candidates_evaluated": order, "gates": gates, "ranked": ranked, "winner": ranked[0] if ranked else None}


def main(argv: list[str] | None = None) -> int:
	p = argparse.ArgumentParser(description=__doc__)
	p.add_argument("--arm", action="append", required=True, help="id=path/to/eval_summary.json")
	p.add_argument("--rule", type=Path, default=None)
	p.add_argument("--pair", action="append", default=[], help="a,b: paired bootstrap of a minus b")
	p.add_argument("--seed", type=int, default=20261202)
	p.add_argument("--out", type=Path, required=True)
	args = p.parse_args(argv)

	arms: dict[str, dict[str, Any]] = {}
	for spec in args.arm:
		aid, path = spec.split("=", 1)
		arms[aid] = arm_metrics(json.loads(Path(path).read_text(encoding="utf-8")))
		arms[aid]["path"] = path
	out: dict[str, Any] = {"arms": {}}
	if args.rule is not None:
		out["selection"] = apply_rule(arms, json.loads(args.rule.read_text(encoding="utf-8")))
		out["rule"] = str(args.rule)
	pairs = {}
	for spec in args.pair:
		a, b = spec.split(",")
		if arms[a]["_seeds"] != arms[b]["_seeds"]:
			raise SystemExit(f"layouts differ between {a} and {b}")
		pairs[f"{a}-{b}"] = {
			"dual": paired_bootstrap_ci(arms[a]["_dual_vec"], arms[b]["_dual_vec"], seed=args.seed),
			"branch": paired_bootstrap_ci(arms[a]["_branch_vec"], arms[b]["_branch_vec"], seed=args.seed),
		}
	out["paired_bootstrap"] = pairs
	for aid, a in arms.items():
		out["arms"][aid] = {k: v for k, v in a.items() if not k.startswith("_")}
	args.out.parent.mkdir(parents=True, exist_ok=True)
	args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
	brief = {
		aid: {k: a[k] for k in ("dual_success", "dual_wilson_95", "branch_success", "brick_lost", "drop_near", "drop_far", "timeout", "height_reject_low", "height_reject_high", "wrong_plate_ready", "collision_branches", "signal_moving_rate")}
		for aid, a in out["arms"].items()
	}
	print(json.dumps({"brief": brief, "selection": out.get("selection"), "pairs": {k: {"dual": [v["dual"]["mean_diff"], v["dual"]["ci_95"]], "branch": [v["branch"]["mean_diff"], v["branch"]["ci_95"]]} for k, v in pairs.items()}}, indent=2))
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
