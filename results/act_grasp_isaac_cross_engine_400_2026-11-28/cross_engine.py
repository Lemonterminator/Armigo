"""Isaac drift baseline vs MuJoCo on the same G0 seeds: per-arm totals, paired McNemar, prior error stats."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("E:/digital_twin_armigo-collection")
spec = importlib.util.spec_from_file_location("g0p", ROOT / "scripts/vla/eval_g0_protocol.py")
g0p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g0p)

# Isaac eval roots (seed sets merged per arm) and the tag of their arm directories
ISAAC_ROOTS = [Path(p) for p in (sys.argv[2:] or ["F:/scratch/isaac-robust/drift-cpu"])]
TAG = "isaaccpu"
ISAAC_DIRS = {
	"script": "scripted-vote-alarm-" + TAG,
	"B": "act-clean-lr1e-4-best-vote-alarm-r50-fp32-" + TAG,
	"r1_it60": "act-r1-iter-0060-vote-alarm-r50-fp32-" + TAG,
	"r2_it40": "act-r2-iter-0040-vote-alarm-r50-fp32-" + TAG,
}
_G0, _DET = Path("F:/scratch/grpo/g0-200-fp32"), Path("F:/scratch/grpo/g0h-200-fp32")
MJ_DIRS = {  # G0 set (5100001-5100200) and det200 set (7100001-7100200), as in results/act_grasp_g0_per_seed_2026-11-28
	"script": [Path("C:/scratch/reverse-act/g0-200/scripted-vote-alarm"), _DET / "scripted-vote-alarm"],
	"B": [_G0 / "act-clean-lr1e-4-best-vote-alarm-r50-fp32", _DET / "act-clean-lr1e-4-best-vote-alarm-r50-fp32"],
	"r1_it60": [_G0 / "act-r1-iter-0060-vote-alarm-r50-fp32", _DET / "act-r1-iter-0060-vote-alarm-r50-fp32"],
	"r2_it40": [_G0 / "act-r2-iter-0040-vote-alarm-r50-fp32", _DET / "act-r2-iter-0040-vote-alarm-r50-fp32"],
}


def merged(dirs, loader):
	out = {}
	for d in dirs:
		if (d / "results.jsonl").exists():
			for s, r in loader(d).items():
				if s in out:
					raise ValueError(f"seed {s} evaluated twice ({d})")
				out[s] = r
	return out


def rows(path: Path) -> dict[int, dict]:
	out = {}
	for ln in (path / "results.jsonl").read_text(encoding="utf-8").splitlines():
		if ln.strip():
			r = json.loads(ln)
			out[int(r["case"][0])] = r
	return out


def stats(v):
	v = np.asarray([x for x in v if x is not None], dtype=float)
	if not len(v):
		return None
	return {"n": int(len(v)), "median": round(float(np.median(v)), 3), "p90": round(float(np.percentile(v, 90)), 3),
			"max": round(float(v.max()), 3)}  # fmt: skip


out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
isaac = {a: merged([r / d for r in ISAAC_ROOTS], g0p.load_arm) for a, d in ISAAC_DIRS.items()}
isaac = {a: v for a, v in isaac.items() if v}
seeds = sorted(set.intersection(*(set(v) for v in isaac.values())))
isaac = {a: {s: v[s] for s in seeds} for a, v in isaac.items()}
mj = {a: {s: r for s, r in merged(MJ_DIRS[a], g0p.load_arm).items() if s in seeds} for a in isaac}
assert all(len(v) == len(seeds) for v in mj.values()), "MuJoCo runs miss seeds"
report = {"seeds": [seeds[0], seeds[-1]], "n": len(seeds), "isaac_roots": [str(r) for r in ISAAC_ROOTS],
		  "isaac": {}, "mujoco": {}, "cross_engine": {}}
for ref in ("script", "B", "r1_it60"):  # r2 vs r1 is in paired_vs_r1_it60
	if ref in isaac:
		report["isaac"][f"paired_vs_{ref}"] = g0p.paired_table(isaac, ref)
		report["mujoco"][f"paired_vs_{ref}"] = g0p.paired_table(mj, ref)
for a in isaac:
	both = {"mujoco": mj[a], "isaac": isaac[a]}
	t = g0p.paired_table(both, "mujoco")["arms"]["isaac"]
	ri, rm = merged([r / ISAAC_DIRS[a] for r in ISAAC_ROOTS], rows), merged(MJ_DIRS[a], rows)
	report["cross_engine"][a] = {
		"mujoco_lifted": sum(r["lifted"] for r in mj[a].values()),
		"isaac_lifted": t["lifted"],
		"isaac_only_lifted": t["win_seeds"],
		"mujoco_only_lifted": t["loss_seeds"],
		"mcnemar_p": t["mcnemar_p"],
		"isaac_failures": t["failures"],
		"mujoco_failures": g0p.paired_table({"m": mj[a]}, "m")["arms"]["m"]["failures"],
		"prior_error_xy_mm": {
			"isaac": stats([(ri[s].get("grasp_prior") or {}).get("error_xy_mm") for s in seeds]),
			"mujoco": stats([(rm[s].get("grasp_prior") or {}).get("error_xy_mm") for s in seeds]),
		},
		"localise_error_xy_mm": {
			"isaac": stats([(ri[s].get("localised") or {}).get("error_xy_mm") for s in seeds]),
			"mujoco": stats([(rm[s].get("localised") or {}).get("error_xy_mm") for s in seeds]),
		},
	}
# per-seed table: both engines
table = []
for s in seeds:
	row = {"seed": s}
	for a in isaac:
		row[f"{a}_mujoco"] = "ok" if mj[a][s]["lifted"] else mj[a][s]["failure"]
		row[f"{a}_isaac"] = "ok" if isaac[a][s]["lifted"] else isaac[a][s]["failure"]
	table.append(row)
(out / "per_seed.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
with (out / "per_seed.csv").open("w", encoding="utf-8", newline="") as fh:
	import csv

	w = csv.DictWriter(fh, fieldnames=list(table[0]))
	w.writeheader()
	w.writerows(table)
(out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
for a, c in report["cross_engine"].items():
	print(f"{a:8s} MuJoCo {c['mujoco_lifted']}/{len(seeds)} Isaac {c['isaac_lifted']}/{len(seeds)}"
		  f" isaac-only {c['isaac_only_lifted']} mujoco-only {c['mujoco_only_lifted']} p={c['mcnemar_p']:.3f}"
		  f" | Isaac fails {c['isaac_failures']} MuJoCo fails {c['mujoco_failures']}"
		  f" | prior err I {c['prior_error_xy_mm']['isaac']} M {c['prior_error_xy_mm']['mujoco']}")  # fmt: skip
for eng in ("isaac", "mujoco"):
	for ref, p in report[eng].items():
		print(eng, ref, {k: (v["lifted"], v["wins_vs_ref"], v["losses_vs_ref"], round(v["mcnemar_p"], 4))
						 for k, v in p["arms"].items()})  # fmt: skip
