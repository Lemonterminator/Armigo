"""Before/after tables for the Isaac gripper alignment reruns.

python analyze.py OUT.md COND=DIR ... (DIR holds <arm>/results.jsonl from eval_act_grasp.py; the first COND is the
re-run baseline). 'old' = the 2026-11-28 400-seed results (per_seed.csv).
"""
import csv, glob, json, statistics as st, sys
from pathlib import Path

HERE = Path(__file__).parent
OLD = {r["seed"]: r for r in csv.DictReader(open(HERE.parent / "act_grasp_isaac_cross_engine_400_2026-11-28" / "per_seed.csv"))}
SEEDS = json.load(open(HERE / "seedset.json"))
ARM_COL = {"script": "script_isaac", "r1": "r1_it60_isaac"}


def load(d):
    rows = {}
    for f in glob.glob(f"{d}/results.jsonl") + glob.glob(f"{d}/*/results.jsonl"):
        for line in open(f):
            r = json.loads(line)
            rows[str(r["case"][0])] = r
    return rows


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))] if v else float("nan")


def table(arm, conds):
    col = ARM_COL[arm]
    old_fail = {str(s) for s in SEEDS[f"{arm}_fail"]}
    ctrl = {str(s) for s in SEEDS["control"]}
    out = [f"### {arm}", "", "| condition | n | lifted | of old failures | of old successes | jaw peak med / p90 / max (N) | hold median (N) | crashes |", "|---|---|---|---|---|---|---|---|"]
    all_seeds = {str(s) for s in SEEDS["seeds"]}
    old_ok = all_seeds - old_fail
    out.append(f"| old run (2026-11-28) | {len(all_seeds)} | {len(old_ok)} | 0/{len(old_fail)} | {len(old_ok)}/{len(old_ok)} | - | - | - |")
    for name, d in conds:
        rows = load(d)
        sel = {s: r for s, r in rows.items() if s in all_seeds}
        lifted = {s for s, r in sel.items() if r.get("lifted")}
        crash = sum(1 for r in sel.values() if str(r.get("error") or "").startswith("crash"))
        gf = [r["grip_force"] for r in sel.values() if r.get("grip_force") and r["grip_force"].get("jaw_peak_n") is not None]
        pk = [g["jaw_peak_n"] for g in gf]
        hold = [g["hold_median_n"] for g in gf if g["hold_median_n"] is not None]
        out.append(
            f"| {name} | {len(sel)} | {len(lifted)} | {len(lifted & old_fail)}/{len(old_fail)} | {len(lifted & old_ok)}/{len(old_ok)} | "
            f"{st.median(pk):.1f} / {q(pk,.9):.1f} / {max(pk):.1f} | {st.median(hold) if hold else float('nan'):.1f} | {crash} |"
        )
    return "\n".join(out)


if __name__ == "__main__":
    arm = sys.argv[1]
    conds = [a.split("=", 1) for a in sys.argv[2:]]
    print(table(arm, conds))
