"""400-seed compliant-contact Isaac rerun: counts and paired McNemar tables.

usage: python analyze400.py C400_DIR [--r3 PATH_TO_r3_results ...]   -> writes tables400.md next to this file.
C400_DIR holds g0/ and det200/, each with scripted-*/ and act-r1-*/ eval_act_grasp arm dirs (results.jsonl).
Rigid-contact and MuJoCo outcomes come from ../act_grasp_isaac_cross_engine_400_2026-11-28/per_seed.csv (not re-run).
"""
import csv, json, sys
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "act_grasp_isaac_cross_engine_400_2026-11-28" / "per_seed.csv"


def mcnemar(w, l):
	n = w + l
	return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(w, l) + 1)) / 2**n)


def load(arm_glob_dirs):
	out = {}
	for d in arm_glob_dirs:
		for line in (d / "results.jsonl").read_text(encoding="utf-8").splitlines():
			if line.strip():
				r = json.loads(line)
				out[int(r["case"][0])] = bool(r["lifted"])
	return out


def pair(a, b, name_a, name_b, seeds=None):
	s = sorted(set(a) & set(b)) if seeds is None else seeds
	w = sum(a[x] and not b[x] for x in s)  # a lifts, b fails
	l = sum(b[x] and not a[x] for x in s)
	return f"| {name_a} vs {name_b} | {len(s)} | {sum(a[x] for x in s)} | {sum(b[x] for x in s)} | {w} | {l} | {mcnemar(w, l):.4g} |"


def main():
	root = Path(sys.argv[1])
	extra = {}
	if "--r3" in sys.argv:
		for p in sys.argv[sys.argv.index("--r3") + 1:]:
			extra.setdefault("r3", []).append(Path(p))
	new = {"script": {}, "r1": {}}
	for sset in ("g0", "det200"):
		for arm, pat in (("script", "scripted-*"), ("r1", "act-r1-*")):
			for d in sorted((root / sset).glob(pat)):
				if (d / "results.jsonl").exists():
					new[arm].update(load([d]))
	old = {k: {} for k in ("script_isaac", "r1_it60_isaac", "script_mujoco", "r1_it60_mujoco")}
	for row in csv.DictReader(OLD.open(encoding="utf-8")):
		for k in old:
			old[k][int(row["seed"])] = row[k] == "ok"
	lines = ["# 400-seed Isaac, compliant contact (k=3e4 N/m, c=300 N s/m) vs rigid (11-28) vs MuJoCo (11-28)", ""]
	lines += ["| arm | n | MuJoCo | Isaac rigid | Isaac compliant |", "|---|---|---|---|---|"]
	for arm, ok, om in (("script", "script_isaac", "script_mujoco"), ("r1 it60", "r1_it60_isaac", "r1_it60_mujoco")):
		key = "script" if arm == "script" else "r1"
		seeds = sorted(new[key])
		lines.append(f"| {arm} | {len(seeds)} | {sum(old[om][s] for s in seeds)} | {sum(old[ok][s] for s in seeds)} | {sum(new[key][s] for s in seeds)} |")
	lines += ["", "Paired, per seed (wins = first arm lifts and second fails; exact two-sided McNemar):", "",
		"| pair | n | lifted A | lifted B | A only | B only | p |", "|---|---|---|---|---|---|---|"]
	lines.append(pair(new["script"], old["script_isaac"], "script compliant", "script rigid"))
	lines.append(pair(new["r1"], old["r1_it60_isaac"], "r1 compliant", "r1 rigid"))
	lines.append(pair(new["script"], old["script_mujoco"], "script compliant", "script MuJoCo"))
	lines.append(pair(new["r1"], old["r1_it60_mujoco"], "r1 compliant", "r1 MuJoCo"))
	lines.append(pair(new["r1"], new["script"], "r1 compliant", "script compliant"))
	common = sorted(set(new["script"]) & set(new["r1"]))
	lines.append(pair(old["r1_it60_isaac"], old["script_isaac"], "r1 rigid", "script rigid", common))
	lines.append(pair(old["r1_it60_mujoco"], old["script_mujoco"], "r1 MuJoCo", "script MuJoCo", common))
	for name, dirs in extra.items():
		a = {}
		for d in dirs:
			a.update(load([d]))
		lines.append(pair(a, new["r1"], f"{name} (given dirs)", "r1 compliant"))
		lines.append(pair(a, new["script"], f"{name} (given dirs)", "script compliant"))
	(HERE / "tables400.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
	print("\n".join(lines))


main()
