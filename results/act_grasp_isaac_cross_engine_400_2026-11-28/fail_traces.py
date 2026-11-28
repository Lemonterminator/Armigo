"""Isaac seeds where the script lifts and an ACT arm fails: grasp-segment traces vs the same arm in MuJoCo and the Isaac script."""
import json, sys
import numpy as np
from pathlib import Path
from grasp_trace import grasp

def feats(case: Path, script_case: Path | None = None):
    g = grasp(case)
    if g is None:
        return None
    z = np.load(case / "branch-0" / "actions.npz")
    a = g["start"]; b = a + g["frames"]
    c = a + (g["close_rel"] if g["close_rel"] is not None else g["frames"] - 1)
    st, ac, eff = z["state_f64"], z["action_f64"], z["effort_frac"]
    err = ac[a:c + 1, :5] - st[a:c + 1, :5]
    out = {"frames": g["frames"], "close_rel": g["close_rel"], "clamp": g["clamp"],
           "lift_err_close": round(float(ac[c, 1] - st[c, 1]), 4),
           "max_track_err": round(float(np.abs(err).max()), 4),
           "track_err_joint": int(np.abs(err).max(axis=0).argmax()),
           "effort_max_pre_close": round(float(eff[a:c + 1].max()), 3),
           "jaw_env": int(z["contact_jaw_env_n"][a:b].max()), "robot_c": int(z["contact_robot_n"][a:b].max()),
           "state_close": st[c, :5], "act_close": ac[c, :5]}
    return out

def run(arm_dirs: dict, script_dir: Path, mj_dirs: dict, seeds, out_json: Path):
    rows = []
    for arm, d in arm_dirs.items():
        for s in seeds:
            ci = d / f"case-{s}"
            if not (ci / "episode.json").exists():
                continue
            ri = json.loads((ci / "episode.json").read_text(encoding="utf-8"))["result"]
            rs = json.loads((script_dir / f"case-{s}" / "episode.json").read_text(encoding="utf-8"))["result"]
            fi = feats(ci)
            if fi is None:
                continue
            fs = feats(script_dir / f"case-{s}")
            cm = mj_dirs[arm] / f"case-{s}"
            fm = feats(cm) if (cm / "episode.json").exists() else None
            rm = json.loads((cm / "episode.json").read_text(encoding="utf-8"))["result"] if fm else None
            row = {"arm": arm, "seed": s, "isaac": "ok" if ri["lifted"] else ri["aborted"] or ri["error"],
                   "script_isaac": "ok" if rs["lifted"] else rs["aborted"],
                   "mujoco": None if rm is None else ("ok" if rm["lifted"] else rm["aborted"] or rm["error"])}
            for k in ("frames", "close_rel", "clamp", "lift_err_close", "max_track_err", "track_err_joint", "effort_max_pre_close", "jaw_env", "robot_c"):
                row[k] = fi[k]
            if fm:
                row["mj_close_rel"] = fm["close_rel"]; row["mj_lift_err_close"] = fm["lift_err_close"]
                row["act_close_diff_vs_mj"] = round(float(np.abs(fi["act_close"] - fm["act_close"]).max()), 4)
                row["state_close_diff_vs_mj"] = round(float(np.abs(fi["state_close"] - fm["state_close"]).max()), 4)
            if fs:
                row["state_close_diff_vs_script"] = round(float(np.abs(fi["state_close"] - fs["state_close"]).max()), 4)
            rows.append(row)
    out_json.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return rows

if __name__ == "__main__":
    R = Path(sys.argv[1]); tag = "isaaccpu"
    names = {"B": "act-clean-lr1e-4-best-vote-alarm-r50-fp32", "r1": "act-r1-iter-0060-vote-alarm-r50-fp32", "r2": "act-r2-iter-0040-vote-alarm-r50-fp32"}
    mjroot = Path(sys.argv[2])
    arm_dirs = {a: R / f"{n}-{tag}" for a, n in names.items()}
    mj = {a: mjroot / n for a, n in names.items()}
    seeds = sorted(int(p.name[5:]) for p in (R / f"scripted-vote-alarm-{tag}").glob("case-*"))
    rows = run(arm_dirs, R / f"scripted-vote-alarm-{tag}", mj, seeds, Path(sys.argv[3]))
    import collections
    for grp, sel in (("isaac_fail&script_ok", lambda r: r["isaac"] != "ok" and r["script_isaac"] == "ok"), ("isaac_ok", lambda r: r["isaac"] == "ok")):
        rs = [r for r in rows if sel(r)]
        v = lambda k: np.array([r[k] for r in rs if r.get(k) is not None], float)
        print(grp, len(rs), "lift_err_close med %.3f p90 %.3f" % (np.median(v("lift_err_close")), np.percentile(v("lift_err_close"), 90)),
              "max_track med %.3f" % np.median(v("max_track_err")), "act_diff_vs_mj med %.3f" % np.median(v("act_close_diff_vs_mj")),
              "effort med %.2f" % np.median(v("effort_max_pre_close")), "jaw_env>0 %d" % sum(r["jaw_env"] > 0 for r in rs))
    for r in rows:
        if r["isaac"] != "ok" and r["script_isaac"] == "ok":
            print({k: r.get(k) for k in ("arm", "seed", "isaac", "mujoco", "clamp", "close_rel", "mj_close_rel", "lift_err_close", "mj_lift_err_close", "max_track_err", "track_err_joint", "act_close_diff_vs_mj", "effort_max_pre_close", "jaw_env", "robot_c")})
