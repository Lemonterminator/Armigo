"""Prefix-sharing validation: a fresh ``grasp_trial`` against grasps restored from a shared prefix (agent/act_grasp.py
``GraspPrefix``), with the deterministic policy (the plain eval server, fp32).

For each seed a worker runs (a) a fresh ``grasp_trial``, (b) a ``GraspPrefix`` and two rollouts restored from it
(the second also checks that restoring twice gives the same twin). Outcomes (lifted, error, grasp_frames) and every
predicted chunk are compared. Small simulator nondeterminism is known (shadow render +-1 px), so the report gives the
match rate and the largest action difference.

	PYTHONPATH=src OMP_NUM_THREADS=1 /e/digital_twin_armigo/.venv/Scripts/python.exe scripts/vla/grpo_prefix_check.py \
		--n 16 --workers 8 --out <scratch>/grpo/prefix-check
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "src", ROOT / "scripts" / "vla"):
	if str(_p) not in sys.path:
		sys.path.insert(0, str(_p))
from digital_twin_armigo.core.local_paths import local_path

DEFAULT_CKPT = local_path("scratch", "reverse-act/ablate/clean-lr1e-4/best")


class _Recording:
	"""Predictor wrapper that keeps every served chunk."""

	def __init__(self, inner) -> None:
		self.inner, self.chunks = inner, []

	def health(self):
		return self.inner.health()

	def predict(self, payload):
		out = self.inner.predict(payload)
		self.chunks.append(np.asarray(out["actions"], dtype=np.float64))
		return out


def _slim(r: dict) -> dict:
	return {k: r.get(k) for k in ("lifted", "error", "aborted", "grasp_frames", "grasp_retries", "brick_dz_m")}


def _check_seed(task: dict) -> dict:
	from eval_act_grasp import make_case

	from digital_twin_armigo.agent.act_grasp import GraspPrefix, grasp_trial
	from digital_twin_armigo.vla.client_policy import ChunkClientPolicy, RemoteChunkPredictor

	seed, url, root = task["seed"], task["url"], Path(task["out"]) / f"seed-{task['seed']}"
	case = make_case(seed, "train", "drift")
	kw = {"localise": "vote", "drift_alarm": True, "prior_source": "perceived"}
	out: dict = {"seed": seed}

	def policy(remote):
		rec = _Recording(remote)
		return rec, ChunkClientPolicy(rec, replan_interval=50, temporal_ensemble=None)

	with RemoteChunkPredictor(url, timeout_s=300.0) as remote:
		t0 = time.perf_counter()
		rec, pol = policy(remote)
		try:
			fresh = grasp_trial(case, root / "fresh", policy=pol, **kw)
		finally:
			pol.close()
		out["fresh"], out["fresh_chunks"], out["fresh_s"] = _slim(fresh), rec.chunks, time.perf_counter() - t0
		t0 = time.perf_counter()
		prefix = GraspPrefix(case, root / "shared", **kw)
		out["prefix_s"], out["prefix_error"] = time.perf_counter() - t0, prefix.error
		res = []
		for i in range(2):
			t0 = time.perf_counter()
			rec, pol = policy(remote)
			try:
				r = prefix.rollout(pol)
			finally:
				pol.close()
			res.append((_slim(r), rec.chunks, time.perf_counter() - t0))
		prefix.close()
	out["restored"] = [r[0] for r in res]
	out["restored_chunks"] = [r[1] for r in res]
	out["restored_s"] = [r[2] for r in res]
	shutil.rmtree(root, ignore_errors=True)
	return out


def _compare(a: list, b: list) -> tuple[bool, float]:
	"""``(same number of chunks, max |action difference| over the common chunks)``."""
	if not a or not b:
		return len(a) == len(b), 0.0
	return len(a) == len(b), max(float(np.abs(x - y).max()) for x, y in zip(a, b, strict=False))


def main(argv: list[str] | None = None) -> int:
	from eval_closed_loop import managed_policy_server

	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
	ap.add_argument("--seed0", type=int, default=6200001)
	ap.add_argument("--n", type=int, default=16)
	ap.add_argument("--workers", type=int, default=8)
	ap.add_argument("--out", type=Path, required=True)
	ap.add_argument("--precision", choices=("bf16", "fp32"), default="fp32")
	a = ap.parse_args(argv)
	if str(a.out).upper().startswith("C:"):
		raise SystemExit("output must not be on C:")
	a.out.mkdir(parents=True, exist_ok=True)
	with (
		managed_policy_server(ckpt=a.ckpt, precision=a.precision, log_dir=a.out / "server") as url,
		ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as pool,
	):
		rows = list(pool.map(_check_seed, [{"seed": a.seed0 + i, "url": url, "out": str(a.out)} for i in range(a.n)]))
	keys = ("lifted", "error", "aborted", "grasp_frames")
	rep = {"n": len(rows), "precision": a.precision, "seeds": []}
	same = {"fresh_vs_restored": 0, "restored_vs_restored": 0}
	first_diff, all_diff = [], []
	for r in rows:
		f, r1, r2 = r["fresh"], *r["restored"]
		o1 = all(f[k] == r1[k] for k in keys)
		o2 = all(r1[k] == r2[k] for k in keys)
		n1, d1 = _compare(r["fresh_chunks"], r["restored_chunks"][0])
		first = (
			float(np.abs(r["fresh_chunks"][0] - r["restored_chunks"][0][0]).max())
			if r["fresh_chunks"] and r["restored_chunks"][0]
			else 0.0
		)
		n2, d2 = _compare(r["restored_chunks"][0], r["restored_chunks"][1])
		same["fresh_vs_restored"] += bool(o1 and n1)
		same["restored_vs_restored"] += bool(o2 and n2)
		first_diff.append(first)
		all_diff.append(d1)
		rep["seeds"].append(
			{
				"seed": r["seed"], "fresh": f, "restored": r1, "restored2": r2, "outcome_match": o1,
				"chunk_count_match": n1, "first_chunk_maxdiff": first, "all_chunks_maxdiff": d1,
				"restored_repeat_match": bool(o2 and n2), "restored_repeat_maxdiff": d2,
				"fresh_s": r["fresh_s"], "prefix_s": r["prefix_s"], "restored_s": r["restored_s"],
			}
		)  # fmt: skip
	rep["match_rate_fresh_vs_restored"] = same["fresh_vs_restored"] / max(1, len(rows))
	rep["match_rate_restored_repeat"] = (
		same["restored_repeat_match"] if False else same["restored_vs_restored"] / max(1, len(rows))
	)
	rep["first_chunk_maxdiff_max"] = max(first_diff, default=0.0)
	rep["first_chunk_exact_frac"] = float(np.mean([d == 0.0 for d in first_diff])) if first_diff else None
	rep["all_chunks_maxdiff_max"] = max(all_diff, default=0.0)
	rep["mean_fresh_s"] = float(np.mean([r["fresh_s"] for r in rows]))
	rep["mean_prefix_s"] = float(np.mean([r["prefix_s"] for r in rows]))
	rep["mean_restored_s"] = float(np.mean([x for r in rows for x in r["restored_s"]]))
	(a.out / "report.json").write_text(json.dumps(rep, indent=2, default=float), encoding="utf-8")
	print(json.dumps({k: v for k, v in rep.items() if k != "seeds"}, indent=2))
	for s in rep["seeds"]:
		print(
			s["seed"], "match" if s["outcome_match"] and s["chunk_count_match"] else "DIFF",
			s["fresh"]["lifted"], s["restored"]["lifted"], s["restored2"]["lifted"],
			f"first={s['first_chunk_maxdiff']:.2e} all={s['all_chunks_maxdiff']:.2e}",
			f"frames {s['fresh']['grasp_frames']}/{s['restored']['grasp_frames']}/{s['restored2']['grasp_frames']}",
		)  # fmt: skip
	return 0


if __name__ == "__main__":
	os.environ.setdefault("OMP_NUM_THREADS", "1")
	raise SystemExit(main())
