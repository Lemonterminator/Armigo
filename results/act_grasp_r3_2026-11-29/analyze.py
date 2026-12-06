"""Paired analysis of r3 vs r1/r2/B/script on the 400 G0 seeds (+ centering distributions, DR check)."""
import csv, glob, json, math, os, sys
import numpy as np

def exact_p(k, n):
	if n == 0: return 1.0
	k = min(k, n - k)
	return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
ROOT = "F:/scratch/r3/eval400"
OLD = "results/act_grasp_g0_per_seed_2026-11-28/per_seed.csv"
OUT = "results/act_grasp_r3_2026-11-29"

def load(set_, pat):
    d = glob.glob(f"{ROOT}/{set_}/{pat}")[0]
    rows = {}
    for l in open(d + "/results.jsonl"):
        r = json.loads(l); rows[r["case"][0]] = r
    return rows

arms = {}
for s in ("g0", "det200"):
    for name, pat in (("r3", "act-run-*"), ("r1", "act-r1-*"), ("script", "scripted-*")):
        for k, r in load(s, pat).items():
            arms.setdefault(name, {})[k] = r
old = {int(r["seed"]): r for r in csv.DictReader(open(OLD))}
seeds = sorted(arms["r3"])
assert len(seeds) == 400 and all(k in arms["r1"] for k in seeds), len(seeds)
lift = {n: np.array([int(bool(arms[n][k]["lifted"])) for k in seeds]) for n in arms}
for n, col in (("B", "B_lifted"), ("r2", "r2_it40_lifted"), ("r1_old", "r1_it60_lifted"), ("script_old", "script_lifted")):
    lift[n] = np.array([int(old[k][col]) for k in seeds])
def mcn(a, b):
    n10 = int(((a == 1) & (b == 0)).sum()); n01 = int(((a == 0) & (b == 1)).sum())
    p = exact_p(n10, n10 + n01)
    return n10, n01, p
out = {"lifted_400": {n: int(v.sum()) for n, v in lift.items()}, "paired_r3_vs": {}}
for n in ("r1", "r1_old", "r2", "B", "script"):
    a, b, _ = mcn(lift["r3"], lift[n]); out["paired_r3_vs"][n] = {"r3_only": a, "other_only": b, "p": mcn(lift["r3"], lift[n])[2]}
out["r1_rerun_vs_old_disagree"] = int((lift["r1"] != lift["r1_old"]).sum())
out["script_rerun_vs_old_disagree"] = int((lift["script"] != lift["script_old"]).sum())
# per-set
out["per_set"] = {}
for s, (lo, hi) in {"g0": (5100001, 5100200), "det200": (7100001, 7100200)}.items():
    m = np.array([lo <= k <= hi for k in seeds])
    out["per_set"][s] = {n: int(v[m].sum()) for n, v in lift.items()}
# centering
def cen(n, only_lifted=False):
    e, a, t = [], [], []
    for k in seeds:
        r = arms[n][k]; c = r.get("centering")
        if not c or not c.get("closed"): continue
        if only_lifted and not r["lifted"]: continue
        e.append(c["eff_offset_mm"]); a.append(abs(c["across_mm"])); t.append(c["offset_mm"])
    e, a, t = map(np.array, (e, a, t))
    q = lambda x, p: float(np.percentile(x, p))
    return {"n": len(e), "eff_median": q(e, 50), "eff_p90": q(e, 90), "eff_gt3": float((e > 3).mean()), "eff_gt5": float((e > 5).mean()),
            "across_median": q(a, 50), "across_p90": q(a, 90), "total_median": q(t, 50), "total_p90": q(t, 90)}
out["centering"] = {n: cen(n) for n in ("r3", "r1", "script")}
# near-miss: failure types
from collections import Counter
out["failures"] = {n: dict(Counter((arms[n][k].get("verdict") or "?") for k in seeds if not arms[n][k]["lifted"])) for n in ("r3", "r1", "script")}
# DR check
dr = {}
for d in ("off", "hard"):
    for f in sorted(glob.glob(f"F:/scratch/r3/drval/{d}/*/results.jsonl")):
        tag = os.path.basename(os.path.dirname(f)).split("-vote")[0]
        rows = [json.loads(l) for l in open(f)]
        dr.setdefault(d, {})[tag] = sum(bool(r["lifted"]) for r in rows), len(rows)
out["drval"] = dr
json.dump(out, open(f"{OUT}/analysis.json", "w"), indent=1)
print(json.dumps(out, indent=1))
with open(f"{OUT}/per_seed_r3.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["seed", "script", "B", "r1", "r2", "r3", "r3_failure", "r3_eff_offset_mm", "r1_eff_offset_mm"])
    for i, k in enumerate(seeds):
        c3 = arms["r3"][k].get("centering") or {}; c1 = arms["r1"][k].get("centering") or {}
        w.writerow([k, lift["script"][i], lift["B"][i], lift["r1"][i], lift["r2"][i], lift["r3"][i], "" if lift["r3"][i] else arms["r3"][k].get("verdict"), c3.get("eff_offset_mm", ""), c1.get("eff_offset_mm", "")])
