"""Rerun grasp trials (drift protocol) and keep the full per-frame telemetry (brick pose/vel, jaw and pinch forces).

python rerun_tel.py --out DIR --engine isaac|mujoco [--ckpt CKPT] SEED [SEED ...]
"""
import argparse, os, sys
from contextlib import ExitStack
from pathlib import Path

ROOT = Path("E:/digital_twin_armigo-collection")
for p in (ROOT / "src", ROOT / "scripts" / "vla"):
    sys.path.insert(0, str(p))

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--engine", choices=("isaac", "mujoco"), required=True)
ap.add_argument("--ckpt", type=Path, default=None)
ap.add_argument("seeds", type=int, nargs="+")
a = ap.parse_args()
if a.engine == "isaac":
    os.environ["ARMIGO_ISAAC_PHYSICS_DEVICE"] = "cpu"
from eval_act_grasp import make_case
import digital_twin_armigo.agent.act_grasp as ag

_orig = ag._outcome
def _patched(twin, trace, case, **kw):
    twin._write_history(Path(trace_dir[0]) / "final.history.npz")
    return _orig(twin, trace, case, **kw)
ag._outcome = _patched
trace_dir = [None]

factory = None
if a.engine == "isaac":
    from digital_twin_armigo.isaac_bridge.mirror import mirror_cell_factory
    factory = mirror_cell_factory(log_dir=a.out / "isaac-logs")
with ExitStack() as st:
    policy = None
    if a.ckpt is not None:
        from eval_closed_loop import managed_policy_server
        from digital_twin_armigo.vla.client_policy import ChunkClientPolicy, RemoteChunkPredictor
        url = st.enter_context(managed_policy_server(ckpt=a.ckpt, precision="fp32"))
        pred = st.enter_context(RemoteChunkPredictor(url, timeout_s=60.0))
    for s in a.seeds:
        d = a.out / f"case-{s}"
        d.mkdir(parents=True, exist_ok=True)
        trace_dir[0] = d
        if a.ckpt is not None:
            policy = ChunkClientPolicy(pred, replan_interval=50, temporal_ensemble=None)
        r = ag.grasp_trial(make_case(s), d, policy=policy, localise="vote", drift_alarm=True, prior_source="perceived",
                           cell_factory=factory)
        print(s, "lifted", r["lifted"], r.get("aborted"), flush=True)
