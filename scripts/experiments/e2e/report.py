"""Score an acceptance batch of run_arms.py and compare its arms, paired and clustered by layout.

	.venv/Scripts/python scripts/experiments/e2e/report.py --batch e2e-sort

Writes ``<root>/reports/<batch>/{rows.jsonl,summary.json,SUMMARY.md}``. The gate is strict success of B against A:
lower bound of the 95 % CI >= -2 pp.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from digital_twin_armigo.core.local_paths import local_path
from digital_twin_armigo.experiments.stats import bootstrap_ratio

GATE_PP = -2.0
GROUPS = {
	"realistic-drift-B-v7bot-loc-vote-alarm": "A",
	"realistic-drift-B-v7bot-loc-vote-alarm-p-smolvla": "B",
	"realistic-drift-B-v7bot-loc-vote-alarm-g-act-r1-p-smolvla": "C",
	"realistic-fixed-B-v7bot-p-smolvla": "B0",
}
SELF_CONTACT_STRIDE = 3
_CELL = None


def policy_only(strict: bool, placements: list[dict]) -> bool:
	"""Strict success with every carry finished by the policy itself."""
	return bool(strict and placements and all(p["policy"] == "ready_accepted" for p in placements))


def latest_attempts(group_dir: Path, cases: list[str]) -> dict[str, Path | None]:
	"""The last finished attempt of each case; None when the case has no valid run."""
	out = {}
	for cid in cases:
		done = []
		for d in [
			group_dir / cid,
			*sorted(group_dir.glob(f"{cid}-a[0-9]*"), key=lambda p: int(p.name.split("-a")[-1])),
		]:
			status = d / "run_status.json"
			if status.is_file() and json.loads(status.read_text(encoding="utf-8")).get("state") == "done":
				done.append(d)
		out[cid] = done[-1] if done else None
	return out


def self_clearance_mm(path: Path) -> float | None:
	"""Smallest gripper / wrist-camera distance to the base, shoulder and upper arm over the recorded joint states."""
	global _CELL
	from digital_twin_armigo.mujoco_cell.grasp_geometry import Kinematics
	from digital_twin_armigo.mujoco_cell.orbit_scan import self_clearance

	if _CELL is None:
		from digital_twin_armigo.agent.twin_mujoco import sample_case
		from digital_twin_armigo.core.constants import SO101_MJCF_DIR
		from digital_twin_armigo.mujoco_cell.cell import Cell

		cell = Cell(sample_case(1, False, 5), SO101_MJCF_DIR)
		_CELL = cell, Kinematics(cell)
	best = None
	for f in path.glob("branch-*/actions.npz"):
		with np.load(f) as z:
			qs = z["state_f64"][::SELF_CONTACT_STRIDE]
		d = 1000.0 * self_clearance(*_CELL, qs, 0.02)
		best = d if best is None else min(best, d)
	return best


def score(args: tuple[str, str]) -> dict:
	from digital_twin_armigo.agent.twin_mujoco import sample_case
	from digital_twin_armigo.experiments.scoring import score_episode
	from digital_twin_armigo.mujoco_cell.visibility import workspace_visible

	arm, path = args[0], Path(args[1])
	row = score_episode(path)
	result = json.loads((path / "episode.json").read_text(encoding="utf-8"))["result"]
	status = json.loads((path / "run_status.json").read_text(encoding="utf-8"))
	seed, defective, face = json.loads((path / "task.json").read_text(encoding="utf-8"))["case"][:3]
	layout = sample_case(seed, defective, face)
	target, other = (layout.pink, layout.green) if defective else (layout.green, layout.pink)
	placements = result.get("placements") or []
	strict = row["verdict"] == "SUCCESS"
	return {
		"arm": arm,
		"case_id": row["case_id"],
		"layout_id": row["layout_id"],
		"defective": bool(defective),
		"strict": strict,
		"physical": bool(row["physical_success"]),
		"policy_only": policy_only(strict, placements),
		"placements": placements,
		"act_grasps": result.get("act_grasps") or [],
		"root_cause": row["root_cause"],
		"reason_codes": (result.get("health") or {}).get("reason_codes"),
		"failures": [f.get("code") for f in result.get("failures") or []],
		"sim_s": round(row["sim_frames"] / 30.0, 1),
		"target_side": "left" if target[1] > other[1] else "right",
		"in_view": bool(workspace_visible(layout)[0]),
		"self_clearance_mm": self_clearance_mm(path),
		"gl_renderer": status.get("gl_renderer"),
		"attempt": row["attempt"],
	}


def rate(rows: list[dict], key: str) -> dict:
	clusters: dict[str, list[float]] = {}
	for r in rows:
		c = clusters.setdefault(r["layout_id"], [0.0, 0.0])
		c[0] += bool(r[key])
		c[1] += 1
	p, lo, hi = bootstrap_ratio(np.array(list(clusters.values())), B=10_000)
	return {"k": int(sum(bool(r[key]) for r in rows)), "n": len(rows), "rate": p, "ci": [lo, hi]}


def paired(a: list[dict], b: list[dict], key: str) -> dict:
	"""``b - a`` in percentage points over the cases both arms have, bootstrapped over layouts."""
	left = {r["case_id"]: r for r in a}
	clusters: dict[str, list[float]] = {}
	lost = won = 0
	for r in b:
		if (o := left.get(r["case_id"])) is None:
			continue
		c = clusters.setdefault(r["layout_id"], [0.0, 0.0])
		c[0] += int(bool(r[key])) - int(bool(o[key]))
		c[1] += 1
		lost += bool(o[key]) and not r[key]
		won += bool(r[key]) and not o[key]
	p, lo, hi = bootstrap_ratio(np.array(list(clusters.values())), B=10_000)
	return {"diff_pp": 100 * p, "ci_pp": [100 * lo, 100 * hi], "n": int(sum(c[1] for c in clusters.values())), "lost": int(lost), "won": int(won)}  # fmt: skip


def summarise(rows: list[dict], missing: dict[str, list[str]]) -> dict:
	arms = {arm: [r for r in rows if r["arm"] == arm] for arm in GROUPS.values()}
	out: dict = {"missing": missing, "arms": {}, "paired": {}}
	for arm, rs in arms.items():
		if not rs:
			continue
		carries = [p for r in rs for p in r["placements"]]
		out["arms"][arm] = {
			"strict": rate(rs, "strict"),
			"physical": rate(rs, "physical"),
			**({"policy_only": rate(rs, "policy_only")} if carries else {}),
			"carries": len(carries),
			"carry_outcomes": dict(Counter(p["policy"] for p in carries).most_common()),
			"takeovers": sum(p["takeover"] for p in carries),
			"act_grasps": dict(Counter(str(g["error"]) for r in rs for g in r["act_grasps"]).most_common()),
			"strict_by_side": {s: rate([r for r in rs if r["target_side"] == s], "strict") for s in ("left", "right")},
			"strict_by_view": {
				name: rate([r for r in rs if r["in_view"] is v], "strict")
				for name, v in (("inside", True), ("cut_off", False))
			},
			"failure_reasons": dict(
				Counter(
					"+".join(r["reason_codes"] or []) or (r["failures"][-1] if r["failures"] else r["root_cause"])
					for r in rs
					if not r["strict"]
				).most_common()
			),
			"median_sim_s": float(np.median([r["sim_s"] for r in rs])),
			"self_contact_episodes": sum(
				r["self_clearance_mm"] is not None and r["self_clearance_mm"] <= 0.0 for r in rs
			),
			"renderers": dict(Counter(str(r["gl_renderer"]) for r in rs)),
			"reruns": sum((r["attempt"] or 1) > 1 for r in rs),
		}
	for name, (a, b) in {"B-A": ("A", "B"), "C-A": ("A", "C"), "C-B": ("B", "C"), "B-B0": ("B0", "B")}.items():
		if arms[a] and arms[b]:
			out["paired"][name] = {k: paired(arms[a], arms[b], k) for k in ("strict", "physical")}
	if "B-A" in out["paired"]:
		lo = out["paired"]["B-A"]["strict"]["ci_pp"][0]
		complete = not any(missing.values())
		out["gate"] = {"criterion": f"B-A strict, CI lower bound >= {GATE_PP} pp", "lower_bound_pp": lo, "complete": complete, "passed": bool(complete and lo >= GATE_PP)}  # fmt: skip
	return out


def markdown(s: dict) -> str:
	def r(x):
		return f"{x['k']} / {x['n']} ({100 * x['rate']:.1f} %, {100 * x['ci'][0]:.1f}–{100 * x['ci'][1]:.1f})"

	lines = ["| Arm | Strict | Brick in the right bowl | Policy only (strict) | Takeovers | Median task time |", "| --- | --- | --- | --- | ---: | ---: |"]  # fmt: skip
	for arm, v in s["arms"].items():
		po = r(v["policy_only"]) if "policy_only" in v else "–"
		lines.append(f"| {arm} | {r(v['strict'])} | {r(v['physical'])} | {po} | {v['takeovers']} / {v['carries']} | {v['median_sim_s']:.0f} s |")  # fmt: skip
	lines += ["", "| Paired | Strict | Brick in the right bowl | Strict lost / won |", "| --- | --- | --- | --- |"]
	for name, v in s["paired"].items():
		f = [
			f"{v[k]['diff_pp']:+.2f} pp [{v[k]['ci_pp'][0]:+.2f}, {v[k]['ci_pp'][1]:+.2f}]"
			for k in ("strict", "physical")
		]
		lines.append(f"| {name} | {f[0]} | {f[1]} | {v['strict']['lost']} / {v['strict']['won']} |")
	if "gate" in s:
		lines += ["", f"Gate ({s['gate']['criterion']}): **{'pass' if s['gate']['passed'] else 'not passed'}**"]
	return "\n".join(lines) + "\n"


def main() -> int:
	p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	p.add_argument("--root", default=str(local_path("runs_e2e")))
	p.add_argument("--batch", required=True)
	p.add_argument("--workers", type=int, default=12)
	a = p.parse_args()
	base = Path(a.root) / "runs" / a.batch / "mujoco"
	jobs, missing = [], {}
	for group, arm in GROUPS.items():
		plan = base / group / "plan.json"
		if not plan.is_file():
			continue
		found = latest_attempts(base / group, json.loads(plan.read_text(encoding="utf-8"))["cases"])
		missing[arm] = [cid for cid, d in found.items() if d is None]
		jobs += [(arm, str(d)) for d in found.values() if d is not None]
	with ProcessPoolExecutor(a.workers) as pool:
		rows = list(pool.map(score, jobs, chunksize=4))
	out = Path(a.root) / "reports" / a.batch
	out.mkdir(parents=True, exist_ok=True)
	(out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
	s = summarise(rows, missing)
	(out / "summary.json").write_text(json.dumps(s, indent=2) + "\n", encoding="utf-8")
	(out / "SUMMARY.md").write_text(markdown(s), encoding="utf-8")
	sys.stdout.reconfigure(encoding="utf-8")
	print(markdown(s))
	print(json.dumps({k: v for k, v in s.items() if k != "paired"}, indent=1))
	return 0


if __name__ == "__main__":
	sys.exit(main())
