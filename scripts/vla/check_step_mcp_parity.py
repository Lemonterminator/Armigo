"""Step-MCP ``act_grasp`` vs the G0 evaluation entry on the same seeds (ACT grasp hand-off parity).

Builds a ``StepSession`` (realistic profile) with the same ACT client the Step-MCP server would build (replan 50) and
calls ``act_grasp``; compares its trace with an existing ``eval_act_grasp`` arm directory of the same checkpoint and
seeds (G0 flags). Per seed: the grasp-segment start frame, the arm pose and grasp prior handed to the policy, the
grasp / lift segment lengths, the first executed actions, the outcome (held / brick height). A mismatch is reported at
the first differing frame.

	PYTHONPATH=src python scripts/vla/check_step_mcp_parity.py --ckpt F:/scratch/grpo/r1/iter-0060 \\
		--eval-dir F:/scratch/speedacc/m0_repro12/act-r1-iter-0060-vote-alarm-r50-fp32 --seeds 5100001,5100003 \\
		--out F:/scratch/speedacc/m0_mcp_parity
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts" / "vla"):
	if str(p) not in sys.path:
		sys.path.insert(0, str(p))


def _events(case_dir: Path) -> list[dict]:
	return [json.loads(x) for x in (case_dir / "events.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]


def _actions(case_dir: Path) -> np.ndarray | None:
	f = case_dir / "branch-0" / "actions.npz"
	if not f.exists():
		return None
	z = np.load(f)
	key = "action" if "action" in z.files else z.files[0]
	return np.asarray(z[key], dtype=np.float64)


def grasp_summary(case_dir: Path) -> dict:
	"""The grasp hand-off of one trace: grasp-prior event, grasp / lift segments, the actions over them."""
	ev = _events(case_dir)
	seg = {e["id"]: e for e in ev if e["kind"] == "segment"}
	ends = {e["id"]: e for e in ev if e["kind"] == "segment_end"}
	g = next((s for s in seg.values() if s["segment_kind"] == "grasp"), None)
	lift = next((s for s in seg.values() if s["segment_kind"] == "lift"), None)
	prior = next((e for e in ev if e["kind"] == "grasp_prior"), None)
	canon = next((e for e in ev if e["kind"] == "canonical_grasp"), None)
	out = {
		"grasp_start": None if g is None else g["frame"],
		"grasp_frames": None if g is None else ends.get(g["id"], {}).get("frames"),
		"lift_frames": None if lift is None else ends.get(lift["id"], {}).get("frames"),
		"grasp_instruction": None if g is None else g["instruction"],
		"prior": None if prior is None else {k: prior.get(k) for k in ("position_m", "yaw_deg", "valid", "square")},
		"roll_deg": None if canon is None else canon.get("roll_deg"),
		"n_events_to_grasp": None if g is None else sum(e["seq"] < g["seq"] for e in ev),
	}
	acts = _actions(case_dir)
	if acts is not None and g is not None:
		out["actions"] = acts
	return out


ACTION_TOL_RAD = 1e-3  # fp32 CUDA / render-noise jitter of the served ACT (memory: act-run-nondeterminism-cause)


def compare(a: dict, b: dict) -> list[str]:
	diffs = []
	for k in ("grasp_start", "grasp_frames", "lift_frames", "grasp_instruction", "prior", "roll_deg"):
		if a.get(k) != b.get(k):
			diffs.append(f"{k}: eval={a.get(k)!r} mcp={b.get(k)!r}")
	aa, bb = a.get("actions"), b.get("actions")
	if aa is not None and bb is not None:
		n = min(len(aa), len(bb))
		bad = np.nonzero(np.abs(aa[:n] - bb[:n]).max(axis=1) > ACTION_TOL_RAD)[0]
		if len(bad):
			f = int(bad[0])
			diffs.append(
				f"actions differ first at frame {f}: eval={np.round(aa[f], 5).tolist()} mcp={np.round(bb[f], 5).tolist()}"
			)
		if len(aa) != len(bb):
			diffs.append(f"action rows: eval={len(aa)} mcp={len(bb)}")
	return diffs


def main(argv: list[str] | None = None) -> int:
	from eval_act_grasp import make_case
	from eval_closed_loop import managed_policy_server

	from digital_twin_armigo.agent.step_mcp import ACT_REPLAN_INTERVAL, StepSession
	from digital_twin_armigo.vla.client_policy import ChunkClientPolicy, RemoteChunkPredictor

	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("--ckpt", type=Path, required=True)
	ap.add_argument("--eval-dir", type=Path, required=True, help="eval_act_grasp arm directory of the same ckpt")
	ap.add_argument("--seeds", required=True)
	ap.add_argument("--out", type=Path, required=True)
	ap.add_argument("--precision", default="fp32")
	a = ap.parse_args(argv)
	seeds = [int(s) for s in a.seeds.split(",")]
	a.out.mkdir(parents=True, exist_ok=True)
	report = {"ckpt": str(a.ckpt), "eval_dir": str(a.eval_dir), "precision": a.precision, "seeds": {}}
	with managed_policy_server(ckpt=a.ckpt, precision=a.precision) as url:
		for seed in seeds:
			pred = RemoteChunkPredictor(url, timeout_s=30.0)
			health = pred.health()
			policy = ChunkClientPolicy(pred, replan_interval=ACT_REPLAN_INTERVAL)
			case = make_case(seed)
			sess = StepSession(case, "realistic", None, a.out / f"case-{seed}", act_policy=policy)
			res = sess.act_grasp()
			dz = float(sess.backend.cell.brick_pos()[2])
			sess.trace.finish({"act_grasp": res}, {"engine": "mujoco", "student": True})
			sess.backend.close()
			policy.close()
			ev_dir = a.eval_dir / f"case-{seed}"
			lines = (a.eval_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
			rows = {json.loads(x)["case"][0]: json.loads(x) for x in lines if x.strip()}
			ga, gb = grasp_summary(ev_dir), grasp_summary(a.out / f"case-{seed}")
			diffs = compare(ga, gb)
			report["seeds"][seed] = {
				"server_precision": health.get("precision"),
				"server_contract": health.get("input_contract"),
				"eval_lifted": rows[seed]["lifted"],
				"mcp": res,
				"mcp_brick_z_m": round(dz, 5),
				"eval": {k: v for k, v in ga.items() if k != "actions"},
				"mcp_trace": {k: v for k, v in gb.items() if k != "actions"},
				"diffs": diffs,
			}
			print(f"[parity] {seed}: {'MATCH' if not diffs else 'DIFF'} {diffs[:3]}", flush=True)
	(a.out / "parity.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
