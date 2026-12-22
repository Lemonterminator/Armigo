"""Rerun a round of the improvement loop: the code before the fix against the code after it, on the round's new layouts.

	python scripts/experiments/rerun_round.py --round 3 --detector models/detector/sup-v7bot.json --out results/my_round3

For each arm the script checks out the public commit into ``<out>/code/<commit>``, adds the generated brick meshes and
runs the experiment runner of that commit on the frozen suite. Both arms are then scored with the current code and
compared case by case. The same command continues an interrupted run. docs/REPRODUCE.md explains the setup, the cost
and why the numbers can differ from the published ones by a few episodes.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
	sys.path.insert(0, str(REPO / "src"))

from digital_twin_armigo.core.local_paths import local_path  # noqa: E402
from digital_twin_armigo.experiments.report import scan_batch  # noqa: E402
from digital_twin_armigo.experiments.stats import paired_comparison  # noqa: E402

ALL = ("fixed", "recal", "drift")
# Commits of the public history. "published": successes of the control and the candidate, and the number of pairs.
ROUNDS = {
	"1": {
		"control": "9915d4fba6cefb0c40e5e46b531ce066a5e00a15",
		"candidate": "67bc187a701a0bd6392d36f93bbbfaff4b33f89f",
		"suite": "round_01_fresh_192",
		"cameras": ALL,
		"published": {"control": 436, "candidate": 556, "pairs": 576},
	},
	"2b": {
		"control": "67bc187a701a0bd6392d36f93bbbfaff4b33f89f",
		"candidate": "a5baa1e796f688c65c178d448c3ee8e1343128ba",
		"suite": "round_02b_fresh_192",
		"cameras": ALL,
		"published": {"control": 542, "candidate": 563, "pairs": 576},
	},
	"3": {
		"control": "53e03c484ffde3103e2da4f59426cf0a506022e4",
		"candidate": "6f40f8d336569f217c2b14465527180382b3edf7",
		"suite": "round_03_fresh_192",
		"cameras": ("drift",),
		"published": {"control": 187, "candidate": 188, "pairs": 192},
	},
}
ARMS = ("control", "candidate")


def git(*args: str, cwd: Path = REPO) -> str:
	done = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, check=False)
	if done.returncode:
		raise SystemExit(f"git {' '.join(args)} failed: {done.stderr.strip()}")
	return done.stdout.strip()


def checkout(commit: str, code: Path) -> Path:
	"""``commit`` in its own small clone, so the user's repository and its worktree list stay as they are."""
	arm = code / commit[:7]
	if not (arm / ".git").exists():
		found = subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", f"{commit}^{{commit}}"], capture_output=True)
		if found.returncode:
			raise SystemExit(f"commit {commit[:7]} is missing; a shallow clone needs `git fetch --unshallow` first")
		git("clone", "--quiet", "--shared", "--no-checkout", str(REPO), str(arm))
	git("sparse-checkout", "set", "src", "config", "scripts", "assets", cwd=arm)
	git("checkout", "--quiet", "--detach", commit, cwd=arm)
	# The published history leaves out the brick meshes used at the time; the current ones are generated.
	for mesh in (REPO / "assets/meshes").glob("duplo_*.obj"):
		shutil.copyfile(mesh, arm / "assets/meshes" / mesh.name)
	return arm


def run_arm(a, arm: Path, batch: str, suite: str, camera: str) -> int:
	env = {
		**os.environ,
		"PYTHONPATH": str(arm / "src"),
		"PYTHONUTF8": "1",
		"ARMIGO_ROUND_ARM": str(arm),
		"ARMIGO_ROUND_SUITES": str(REPO / "config/agent_bench/v2"),
		"ARMIGO_ANOMALY_PYTHON": str(a.detector_python),
	}
	for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
		env.setdefault(name, "1")
	command = [sys.executable, "-u", str(Path(__file__).with_name("rerun_round_arm.py")), "run"]
	command += ["--root", str(a.out), "--batch", batch, "--suite", suite, "--engine", "mujoco"]
	command += ["--sensing", "realistic", "--camera", camera, "--strategy", "B"]
	command += ["--detector", "v7bot", "--detector-spec", str(a.detector), "--workers", str(a.workers)]
	if a.case_limit:
		command += ["--case-limit", str(a.case_limit)]
	return subprocess.call(command, cwd=arm, env=env)


def rows_of(out: Path, batch: str, suite: str, cameras) -> tuple[list[dict], int]:
	"""Scored rows keyed ``<camera>/<case_id>`` and the number of planned episodes without a finished run."""
	rows, plans = scan_batch(out / "runs" / batch)
	planned = sum(len(cases) for cases in plans.values())
	keep = []
	for row in rows:
		status = json.loads((Path(row["path"]) / "run_status.json").read_text(encoding="utf-8"))
		if status["state"] == "done":
			keep.append({**row, "case_id": f"{row['camera_condition']}/{row['case_id']}"})
	return keep, planned - len(keep)


def main(argv: list[str] | None = None) -> int:
	p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	p.add_argument("--round", required=True, choices=sorted(ROUNDS))
	p.add_argument("--detector", type=Path, required=True, help="sup-v7bot.json of the published detector")
	p.add_argument("--detector-python", default=local_path("anomaly_python"), help="Python with PyTorch")
	p.add_argument("--out", type=Path, required=True)
	p.add_argument("--workers", type=int, default=4, help="parallel episodes; each worker loads the detector")
	p.add_argument("--case-limit", type=int, help="only the first N cases per camera condition, for a quick check")
	p.add_argument("--suite", help="another suite of config/agent_bench/v2 instead of the round's new layouts")
	a = p.parse_args(argv)
	if not Path(a.detector_python).is_file():
		p.error(f"no detector environment at {a.detector_python} (README, inspection agent; or pass --detector-python)")
	if not a.detector.is_file():
		p.error(f"no detector spec at {a.detector}")
	# Not resolve(): on Linux a virtual environment's python is a link that must be called by its own path.
	a.detector_python = Path(os.path.abspath(a.detector_python))
	a.detector, a.out = a.detector.resolve(), a.out.resolve()

	spec = ROUNDS[a.round]
	suite = a.suite or spec["suite"]
	rows, missing = {}, 0
	for name in ARMS:
		arm = checkout(spec[name], a.out / "code")
		batch = f"round-{a.round}-{suite}-{name}"
		for camera in spec["cameras"]:
			print(f"== {name} {spec[name][:7]}, {camera} cameras", flush=True)
			code = run_arm(a, arm, batch, suite, camera)
			if code not in (0, 2):  # 2: some episodes failed to run; counted below
				return code
		rows[name], gone = rows_of(a.out, batch, suite, spec["cameras"])
		missing += gone

	pair = paired_comparison(rows["control"], rows["candidate"])
	result = {
		"round": a.round,
		"suite": suite,
		"commits": {name: spec[name] for name in ARMS},
		"successes": {name: sum(bool(r["physical_success"]) for r in rows[name]) for name in ARMS},
		"paired": pair,
		"episodes_without_result": missing,
	}
	complete = not a.case_limit and not a.suite and not missing
	if complete:
		result["published"] = spec["published"]
	(a.out / f"round-{a.round}-{suite}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
	print(json.dumps(result, indent=2))
	if missing:
		print(f"{missing} episode(s) have no result; run the same command again to retry them", file=sys.stderr)
		return 2
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
