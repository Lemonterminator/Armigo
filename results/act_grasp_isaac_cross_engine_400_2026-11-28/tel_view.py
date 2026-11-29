import json, sys, numpy as np
from pathlib import Path
c = Path(sys.argv[1])
h = np.load(c / "final.history.npz"); z = np.load(c / "branch-0" / "actions.npz")
ev = [json.loads(l) for l in (c / "events.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
segs = [e for e in ev if e["kind"] == "segment" and e.get("segment_kind") in ("grasp", "lift", "regrasp", "retry_grasp")]
print({k: h[k].shape for k in ("tel_brick_pos", "tel_tcp_pos", "tel_jaw_forces")}, "actions", z["state"].shape)
print([ (e["segment_kind"], e["frame"]) for e in ev if e["kind"] == "segment"][-8:])
g = [e for e in ev if e["kind"] == "segment" and e.get("segment_kind") == "grasp"][0]["frame"]
off = h["tel_brick_pos"].shape[0] - z["state"].shape[0]
print("offset tel-actions", off)
bp, tp, jf, cmd = h["tel_brick_pos"], h["tel_tcp_pos"], h["tel_jaw_forces"], z["gripper_cmd"]
b0 = bp[g + off]
step = int(sys.argv[2]) if len(sys.argv) > 2 else 6
for f in range(g, min(len(cmd), g + int(sys.argv[3]) if len(sys.argv) > 3 else len(cmd)), step):
    t = f + off
    print(f"f{f-g:4d} cmd {cmd[f]:.2f} q_grip {z['state_f64'][f,5]:.3f} brick_d(mm) {1000*(bp[t]-b0).round(4)} tcp-brick(mm) {1000*(tp[t]-bp[t]).round(4)} jaw_F {jf[t].round(2)} pinchN {h['tel_pinch_normal'][t].sum():.2f}")
