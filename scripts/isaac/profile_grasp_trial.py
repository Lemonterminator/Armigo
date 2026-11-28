"""Wall-time breakdown of one Isaac grasp trial (eval_act_grasp's scripted arm): bridge calls, client-side remainder.

Wraps the bridge client's calls (``reset`` / ``step`` / ``render`` per camera and depth / checkpoint) with timers, runs
``grasp_trial`` on one case through the Isaac mirror, and writes ``profile.json``: per-call count, total and mean ms,
the share of wall time, frames, and a cProfile of the client process (top functions by cumulative time).

	PYTHONPATH=src python scripts/isaac/profile_grasp_trial.py --seed 5100001 --out F:/scratch/isaac-robust/profile
"""

from __future__ import annotations

import argparse
import collections
import cProfile
import io
import json
import pstats
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "src", ROOT / "scripts" / "vla"):
	if str(_p) not in sys.path:
		sys.path.insert(0, str(_p))


def main(argv: list[str] | None = None) -> int:
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("--seed", type=int, default=5100001)
	ap.add_argument("--out", type=Path, required=True)
	ap.add_argument(
		"--ckpt", type=Path, default=None, help="student checkpoint (spawns a policy server); default scripted"
	)
	a = ap.parse_args(argv)
	from eval_act_grasp import make_case

	from digital_twin_armigo.agent.act_grasp import grasp_trial
	from digital_twin_armigo.isaac_bridge import client as bc
	from digital_twin_armigo.isaac_bridge.mirror import mirror_cell_factory, shared_bridge

	a.out.mkdir(parents=True, exist_ok=True)
	t_start = time.perf_counter()
	bridge = shared_bridge(a.out / "isaac-logs")
	t_cold = time.perf_counter() - t_start
	acc: dict[str, list[float]] = collections.defaultdict(lambda: [0, 0.0])

	def timed(name_fn, fn):
		def wrapper(*args, **kw):
			t0 = time.perf_counter()
			try:
				return fn(*args, **kw)
			finally:
				e = acc[name_fn(*args, **kw)]
				e[0] += 1
				e[1] += time.perf_counter() - t0

		return wrapper

	bridge.reset = timed(lambda *a_, **k: "reset", bridge.reset)
	bridge.step = timed(lambda *a_, **k: "step", bridge.step)
	bridge.render = timed(lambda cam, **k: f"render:{cam}" + (":depth" if k.get("depth") else ""), bridge.render)
	bridge.checkpoint = timed(lambda *a_, **k: "checkpoint", bridge.checkpoint)
	bridge.restore = timed(lambda *a_, **k: "restore", bridge.restore)
	assert isinstance(bridge, bc.IsaacBridge)

	policy, server = None, None
	if a.ckpt is not None:
		from contextlib import ExitStack

		from eval_closed_loop import managed_policy_server

		from digital_twin_armigo.vla.client_policy import ChunkClientPolicy, RemoteChunkPredictor

		server = ExitStack()
		url = server.enter_context(managed_policy_server(ckpt=a.ckpt, precision="fp32"))
		predictor = server.enter_context(RemoteChunkPredictor(url, timeout_s=30.0))
		policy = ChunkClientPolicy(predictor, replan_interval=50)
		predictor.predict = timed(lambda *a_, **k: "policy:predict", predictor.predict)
	prof = cProfile.Profile()
	t0 = time.perf_counter()
	prof.enable()
	result = grasp_trial(
		make_case(a.seed),
		a.out / f"case-{a.seed}",
		policy=policy,
		localise="vote",
		drift_alarm=True,
		cell_factory=mirror_cell_factory(log_dir=a.out / "isaac-logs"),
	)
	prof.disable()
	wall = time.perf_counter() - t0
	if server is not None:
		server.close()
	bridge_total = sum(v[1] for k, v in acc.items() if not k.startswith("policy"))
	s = io.StringIO()
	pstats.Stats(prof, stream=s).sort_stats("cumulative").print_stats(30)
	doc = {
		"seed": a.seed,
		"arm": "scripted" if a.ckpt is None else str(a.ckpt),
		"lifted": result["lifted"],
		"cold_start_s": round(t_cold, 1),
		"trial_wall_s": round(wall, 1),
		"calls": {
			k: {
				"n": v[0],
				"total_s": round(v[1], 2),
				"mean_ms": round(1000 * v[1] / max(v[0], 1), 1),
				"share": round(v[1] / wall, 3),
			}
			for k, v in sorted(acc.items(), key=lambda kv: -kv[1][1])
		},
		"bridge_share": round(bridge_total / wall, 3),
		"client_remainder_s": round(wall - bridge_total - acc.get("policy:predict", [0, 0.0])[1], 1),
		"server_stats": bridge.stats(),
	}
	(a.out / f"profile-{a.seed}-{'scripted' if a.ckpt is None else a.ckpt.parent.name}.json").write_text(
		json.dumps(doc, indent=2, default=str), encoding="utf-8"
	)
	(a.out / f"cprofile-{a.seed}.txt").write_text(s.getvalue(), encoding="utf-8")
	print(json.dumps({k: v for k, v in doc.items() if k != "server_stats"}, indent=2))
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
