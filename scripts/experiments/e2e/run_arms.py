"""Run the arms of the SmolVLA placement acceptance (docs/superpowers/specs/2026-12-15-sort-integration-design.md, 7).

	.venv/Scripts/python scripts/experiments/e2e/run_arms.py --suite e2e_smoke_16 --batch e2e-smoke
	.venv/Scripts/python scripts/experiments/e2e/run_arms.py --suite e2e_sort_800 --batch e2e-sort --arms A,B,C,B0

Starts the policy servers an arm needs, then calls the experiment runner per arm. Rerun the same command to resume;
episodes hit by a policy server error are run again.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
	os.environ.setdefault(_k, "1")

import argparse
import contextlib
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts" / "vla"))

from digital_twin_armigo.core.local_paths import local_path

os.environ.setdefault("ARMIGO_CALIB_CACHE", str(local_path("scratch", "calib_cache")))

ARMS = {
	"A": ["--camera", "drift"],
	"B": ["--camera", "drift", "--placer", "smolvla"],
	"C": ["--camera", "drift", "--placer", "smolvla", "--grasp", "act-r1"],
	"B0": ["--camera", "fixed", "--placer", "smolvla"],
}
SORT_SERVER = ["--max-batch", "8", "--max-wait-ms", "5", "--pad-to-max", "--cuda-graph"]


def gpu_processes() -> str:
	cmd = ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used", "--format=csv,noheader"]
	return subprocess.run(cmd, capture_output=True, text=True, check=False).stdout.strip()


def main() -> int:
	from eval_closed_loop import managed_policy_server

	from digital_twin_armigo.experiments import runner
	from digital_twin_armigo.vla.sort_carry import managed_sort_policy_server

	p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	p.add_argument("--suite", required=True)
	p.add_argument("--batch", required=True)
	p.add_argument("--arms", default="A,B,C,B0")
	p.add_argument("--root", default=str(local_path("runs_e2e")))
	p.add_argument("--workers", type=int, default=12)
	p.add_argument("--case-limit", type=int)
	p.add_argument("--detector-spec", default=str(REPO / "results/anomaly/models-sup/sup-v7bot.json"))
	a = p.parse_args()
	arms = a.arms.split(",")
	if bad := [x for x in arms if x not in ARMS]:
		raise SystemExit(f"unknown arm(s) {bad}; known: {list(ARMS)}")
	logs = Path(a.root) / "servers" / a.batch
	worst = 0
	for arm in arms:
		args = ARMS[arm]
		t0 = time.time()
		print(f"== arm {arm}: {' '.join(args)}; GPU before: {gpu_processes()}", flush=True)
		with contextlib.ExitStack() as stack:
			urls = []
			if "--placer" in args:
				ckpt = Path(runner._policy_spec("smolvla")["checkpoint"])
				cm = managed_sort_policy_server(ckpt=ckpt, log_dir=logs / f"{arm}-sort", extra_args=SORT_SERVER)
				urls += ["--sort-url", stack.enter_context(cm)]
			if "--grasp" in args:
				ckpt = Path(runner._policy_spec("act-r1")["checkpoint"])
				cm = managed_policy_server(ckpt=ckpt, precision="fp32", log_dir=logs / f"{arm}-act")
				urls += ["--act-url", stack.enter_context(cm)]
			limit = [] if a.case_limit is None else ["--case-limit", str(a.case_limit)]
			code = runner.main(
				["run", "--root", a.root, "--sensing", "realistic", "--strategy", "B", "--suite", a.suite]
				+ ["--batch", a.batch, "--workers", str(a.workers), "--detector-spec", a.detector_spec]
				+ ["--est-mib", "40", *args, *urls, *limit]
			)
		worst = max(worst, code)
		print(f"== arm {arm} done in {(time.time() - t0) / 60:.1f} min, exit {code}", flush=True)
		if code == 3:  # disk boundary
			break
	return worst


if __name__ == "__main__":
	sys.exit(main())
