import json, sys
import numpy as np
from pathlib import Path

def grasp(case: Path):
    ev = [json.loads(l) for l in (case / "events.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    segs = [e for e in ev if e["kind"] == "segment" and e.get("segment_kind") == "grasp"]
    if not segs:
        return None
    s = segs[-1]
    end = next((e["frame"] for e in ev if e["kind"] == "segment_end" and e.get("id") == s["id"]), None)
    z = np.load(case / "branch-0" / "actions.npz")
    a, b = s["frame"], end
    g = {k: z[k][a:b] for k in z}
    cw = next((e for e in ev if e["kind"] == "clamp_wait" and e.get("id") == s["id"]), {})
    cmd = g["gripper_cmd"]
    close = int(np.argmax(cmd < cmd[0] - 0.1)) if (cmd < cmd[0] - 0.1).any() else None
    return {"start": a, "frames": b - a, "close_rel": close, "cmd0": float(cmd[0]), "cmd_end": float(cmd[-1]),
            "state_close": g["state_f64"][close].round(3).tolist() if close is not None else None,
            "state_end": g["state_f64"][-1].round(3).tolist(),
            "jaw_env_max": int(g["contact_jaw_env_n"].max()), "robot_contact_max": int(g["contact_robot_n"].max()),
            "effort_end": float(g["effort_frac"][-1]), "clamp": cw.get("outcome"), "grip_err_min": cw.get("grip_err_min")}

if __name__ == "__main__":
  for p in sys.argv[1:]:
    print(p, json.dumps(grasp(Path(p))))
