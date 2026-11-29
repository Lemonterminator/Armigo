"""Isaac (CPU PhysX, rigid contact) 400-seed held-out eval of r3 vs the earlier r1/r2/B/script Isaac runs (paired)."""
import csv, glob, json, math
from collections import Counter
import numpy as np
OLD = "results/act_grasp_isaac_cross_engine_400_2026-11-28/per_seed.csv"
OUT = "results/act_grasp_r3_2026-11-29"
def exact_p(k, n):
	if n == 0: return 1.0
	k = min(k, n - k)
	return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
old = {int(r["seed"]): r for r in csv.DictReader(open(OLD))}
r3 = {}
for f in glob.glob("F:/scratch/r3/isaac-rigid/*/act-run-*/results.jsonl"):
	for l in open(f):
		r = json.loads(l); r3[r["case"][0]] = r
seeds = sorted(old); assert sorted(r3) == seeds, (len(r3), len(seeds))
fail = {"r3": {k: ("ok" if r3[k]["lifted"] else str(r3[k].get("error") or r3[k].get("aborted") or "unknown")) for k in seeds}}
for n, c in (("script", "script_isaac"), ("B", "B_isaac"), ("r1", "r1_it60_isaac"), ("r2", "r2_it40_isaac")):
	fail[n] = {k: old[k][c] for k in seeds}
lift = {n: np.array([int(v[k] == "ok") for k in seeds]) for n, v in fail.items()}
def mcn(a, b):
	x = int(((lift[a] == 1) & (lift[b] == 0)).sum()); y = int(((lift[a] == 0) & (lift[b] == 1)).sum())
	return {"a_only": x, "b_only": y, "p": exact_p(x, x + y)}
out = {"lifted_400": {n: int(v.sum()) for n, v in lift.items()}, "per_set": {}}
for s, (lo, hi) in {"g0": (5100001, 5100200), "det200": (7100001, 7100200)}.items():
	m = np.array([lo <= k <= hi for k in seeds]); out["per_set"][s] = {n: int(v[m].sum()) for n, v in lift.items()}
out["paired"] = {f"{a}_vs_{b}": mcn(a, b) for a, b in (("r3", "r1"), ("r3", "script"), ("r1", "script"), ("r3", "r2"), ("r3", "B"))}
out["failure_types"] = {n: dict(Counter(v for v in fail[n].values() if v != "ok")) for n in fail}
# seeds where r3 differs from r1
out["r3_only_seeds"] = [k for i, k in enumerate(seeds) if lift["r3"][i] and not lift["r1"][i]]
out["r1_only_seeds"] = [k for i, k in enumerate(seeds) if lift["r1"][i] and not lift["r3"][i]]
json.dump(out, open(f"{OUT}/isaac_rigid_analysis.json", "w"), indent=1)
with open(f"{OUT}/per_seed_isaac_rigid.csv", "w", newline="") as f:
	w = csv.writer(f); w.writerow(["seed", "script", "B", "r1", "r2", "r3"])
	for k in seeds: w.writerow([k] + [fail[n][k] for n in ("script", "B", "r1", "r2", "r3")])
print(json.dumps(out, indent=1))
