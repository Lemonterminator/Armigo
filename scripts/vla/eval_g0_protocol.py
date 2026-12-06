"""Frozen G0 grasp protocol (2026-11-28): run arms on a named seed set and compare them per seed.

The protocol is fixed here, not on the command line: v3 cases, ``drift`` cameras, oracle bowls, ``--localise vote
--drift-alarm --replan-interval 50``, the controller-perceived grasp prior, fp32 student inference, 12 + 12 workers.
Every arm runs through ``eval_act_grasp.py`` with exactly those flags; only the checkpoint and the seed set vary.

Arms: ``scripted`` (the scripted grasp, no planner overrides) or ``NAME=CKPT`` (an ACT checkpoint). The first arm is
the reference unless ``--reference`` names another. Outputs in ``--out``:

- ``<arm-dir>/results.jsonl`` + ``summary.json`` (eval_act_grasp's own files)
- ``per_seed.csv`` / ``per_seed.json``: one row per seed, ``<arm>_lifted`` and ``<arm>_failure`` per arm
- ``paired.json``: per arm vs the reference, lifted count, wins / losses and the exact McNemar p (two-sided binomial)
- ``protocol.json``: the fixed flags, seed set, arms, git commit

Seed sets (vla/eval_seeds.py): ``g0`` 5100001-5100200 and ``det200`` 7100001-7100200 are development sets (both were
used to pick checkpoints); ``final`` 8100001-8100400 is the final test and needs ``--confirm-final``.

	PYTHONPATH=src python scripts/vla/eval_g0_protocol.py --seeds g0 --out F:/scratch/g0p/g0 \\
		scripted B=C:/scratch/reverse-act/ablate/clean-lr1e-4/best r1=F:/scratch/grpo/r1/iter-0060

``--analyze-only DIR [DIR ...]`` skips the runs and builds the tables from existing eval_act_grasp output dirs (arm
directories under each DIR; one DIR per seed set may be given, they are concatenated by seed).
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
	sys.path.insert(0, str(ROOT / "src"))

from digital_twin_armigo.vla.eval_seeds import SEED_SETS

EVAL = ROOT / "scripts" / "vla" / "eval_act_grasp.py"
PROTOCOL_FLAGS = (
	"--split", "train",
	"--cameras", "drift",
	"--localise", "vote",
	"--drift-alarm",
	"--replan-interval", "50",
	"--prior-source", "perceived",
	"--precision", "fp32",
	"--workers", "12",
	"--student-workers", "12",
)  # fmt: skip


def mcnemar_exact(wins: int, losses: int) -> float:
	"""Two-sided exact McNemar p: the discordant pairs under Binomial(wins + losses, 1/2)."""
	n = wins + losses
	if n == 0:
		return 1.0
	k = min(wins, losses)
	return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


def failure_code(row: dict) -> str:
	if row.get("lifted"):
		return ""
	return str(row.get("aborted") or row.get("error") or "unknown")


def load_arm(arm_dir: Path) -> dict[int, dict]:
	"""``seed -> {"lifted": bool, "failure": str}`` from one eval_act_grasp arm directory."""
	out: dict[int, dict] = {}
	for line in (arm_dir / "results.jsonl").read_text(encoding="utf-8").splitlines():
		if line.strip():
			r = json.loads(line)
			out[int(r["case"][0])] = {"lifted": bool(r["lifted"]), "failure": failure_code(r)}
	return out


def merge_arms(per_dir: list[dict[str, dict[int, dict]]]) -> dict[str, dict[int, dict]]:
	"""Concatenate arms of the same name across seed-set directories (a seed seen twice is an error)."""
	arms: dict[str, dict[int, dict]] = {}
	for d in per_dir:
		for name, rows in d.items():
			dst = arms.setdefault(name, {})
			if dup := set(dst) & set(rows):
				raise ValueError(f"arm {name}: seeds evaluated twice, e.g. {min(dup)}")
			dst.update(rows)
	return arms


def paired_table(arms: dict[str, dict[int, dict]], reference: str) -> dict:
	"""Per arm: n, lifted, and wins / losses / McNemar p against ``reference`` on the seeds both arms ran."""
	ref = arms[reference]
	res: dict = {"reference": reference, "arms": {}}
	for name, rows in arms.items():
		common = sorted(set(rows) & set(ref))
		wins = [s for s in common if rows[s]["lifted"] and not ref[s]["lifted"]]
		losses = [s for s in common if ref[s]["lifted"] and not rows[s]["lifted"]]
		fails: dict[str, int] = {}
		for r in rows.values():
			if not r["lifted"]:
				fails[r["failure"]] = fails.get(r["failure"], 0) + 1
		res["arms"][name] = {
			"n": len(rows),
			"lifted": sum(r["lifted"] for r in rows.values()),
			"failures": dict(sorted(fails.items())),
			"paired_n": len(common),
			"wins_vs_ref": len(wins),
			"losses_vs_ref": len(losses),
			"mcnemar_p": mcnemar_exact(len(wins), len(losses)),
			"win_seeds": wins,
			"loss_seeds": losses,
		}
	return res


def write_tables(arms: dict[str, dict[int, dict]], reference: str, out: Path) -> dict:
	out.mkdir(parents=True, exist_ok=True)
	names = list(arms)
	seeds = sorted(set().union(*(set(r) for r in arms.values())))
	rows = []
	for s in seeds:
		row: dict = {"seed": s}
		for n in names:
			r = arms[n].get(s)
			row[f"{n}_lifted"] = "" if r is None else int(r["lifted"])
			row[f"{n}_failure"] = "" if r is None else r["failure"]
		rows.append(row)
	with (out / "per_seed.csv").open("w", newline="", encoding="utf-8") as fh:
		w = csv.DictWriter(fh, fieldnames=list(rows[0]))
		w.writeheader()
		w.writerows(rows)
	(out / "per_seed.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
	paired = paired_table(arms, reference)
	(out / "paired.json").write_text(json.dumps(paired, indent=2), encoding="utf-8")
	return paired


def discover(dirs: list[Path], alias: dict[str, str]) -> dict[str, dict[int, dict]]:
	"""Arms found under each dir (subdirectories with a results.jsonl), renamed through ``alias`` (dir name -> arm)."""
	per_dir = []
	for d in dirs:
		found = {}
		for sub in sorted(p for p in d.iterdir() if (p / "results.jsonl").exists()):
			found[alias.get(sub.name, sub.name)] = load_arm(sub)
		per_dir.append(found)
	return merge_arms(per_dir)


def parse_arm(spec: str) -> tuple[str, Path | None]:
	if spec == "scripted":
		return "scripted", None
	name, sep, ckpt = spec.partition("=")
	if not sep or not name or not ckpt:
		raise argparse.ArgumentTypeError(f"arm must be 'scripted' or NAME=CKPT, got {spec!r}")
	return name, Path(ckpt)


# Robustness axes on top of the fixed protocol (defaults: the G0 protocol itself). ``cameras``: fixed, jitter_extrinsic
# (recal: moved, then calibrated) or drift (calibrated, then moved; the G0 condition).
DEFAULT_CONDITION = {
	"engine": "mujoco",
	"cameras": "drift",
	"mass_scale": 1.0,
	"friction_scale": 1.0,
	"contact_dr": "off",
	"prior_offset_mm": 0.0,
	"prior_yaw_offset_deg": 0.0,
	"isaac_physics": "gpu",
	"executor": "legacy",
	"approach_scale": 1.0,
}


def condition_flags(cond: dict) -> list[str]:
	"""PROTOCOL_FLAGS with the condition's camera mode, plus its engine / perturbation flags when not default."""
	flags = list(PROTOCOL_FLAGS)
	flags[flags.index("--cameras") + 1] = str(cond["cameras"])
	for key, flag in (
		("mass_scale", "--mass-scale"),
		("friction_scale", "--friction-scale"),
		("prior_offset_mm", "--prior-offset-mm"),
		("prior_yaw_offset_deg", "--prior-yaw-offset-deg"),
	):
		if float(cond[key]) != DEFAULT_CONDITION[key]:
			flags += [flag, f"{float(cond[key]):g}"]
	if cond["contact_dr"] != "off":
		flags += ["--contact-dr", str(cond["contact_dr"])]
	if cond["executor"] != "legacy":
		flags += ["--executor", str(cond["executor"])]
	if float(cond["approach_scale"]) != 1.0:
		flags += ["--approach-scale", f"{float(cond['approach_scale']):g}"]
	if cond["engine"] != "mujoco":
		flags += ["--engine", str(cond["engine"])]
		if cond["isaac_physics"] != "gpu":
			flags += ["--isaac-physics", str(cond["isaac_physics"])]
	return flags


def arm_dir_name(ckpt: Path | None, cond: dict | None = None) -> str:
	"""The directory eval_act_grasp writes for an arm under ``condition_flags(cond)`` (its own naming rule; the camera
	mode is not part of it, so each camera condition needs its own ``--out``)."""
	c = {**DEFAULT_CONDITION, **(cond or {})}
	isaac_tag = "-isaaccpu" if c["isaac_physics"] == "cpu" else "-isaac"
	engine_tag = (isaac_tag if c["engine"] == "isaac" else "") + (f"-dr{c['contact_dr']}" if c["contact_dr"] != "off" else "") + (
		(f"-m{c['mass_scale']:g}" if c["mass_scale"] != 1.0 else "")
		+ (f"-f{c['friction_scale']:g}" if c["friction_scale"] != 1.0 else "")
	)
	pub = "-pub" if c["executor"] == "public" else ""
	if ckpt is None:
		scale = f"-as{c['approach_scale']:g}" if c["approach_scale"] != 1.0 else ""
		return "scripted" + scale + "-vote-alarm" + pub + engine_tag
	prior_tag = (f"-po{c['prior_offset_mm']:g}" if c["prior_offset_mm"] else "") + (
		f"-pyaw{c['prior_yaw_offset_deg']:g}" if c["prior_yaw_offset_deg"] else ""
	)
	return f"act-{ckpt.parent.name}-{ckpt.name}-vote-alarm-r50-fp32" + prior_tag + pub + engine_tag


def git_commit() -> str | None:
	try:
		return subprocess.run(
			["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
		).stdout.strip()
	except (OSError, subprocess.CalledProcessError):
		return None


def main(argv: list[str] | None = None) -> int:
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("arms", nargs="*", type=parse_arm, help="'scripted' or NAME=CKPT; the first is the reference")
	ap.add_argument("--out", type=Path, required=True)
	ap.add_argument("--seeds", choices=sorted(SEED_SETS), default="g0")
	ap.add_argument("--confirm-final", action="store_true", help="required for --seeds final (the final test set)")
	ap.add_argument("--reference", default=None, help="arm name to compare against (default: the first arm)")
	ap.add_argument("--analyze-only", type=Path, nargs="+", default=None, help="existing eval dirs: tables only")
	ap.add_argument("--alias", action="append", default=[], help="DIRNAME=ARM: rename an arm directory in the tables")
	ap.add_argument("--dry-run", action="store_true", help="print the eval commands, run nothing")
	ap.add_argument("--limit", type=int, default=None, help="only the first N seeds of the set")
	ap.add_argument("--engine", choices=("mujoco", "isaac"), default="mujoco")
	ap.add_argument("--cameras", choices=("fixed", "jitter_extrinsic", "drift"), default="drift")
	ap.add_argument("--isaac-physics", choices=("gpu", "cpu"), default="gpu", help="with --engine isaac")
	ap.add_argument("--mass-scale", type=float, default=1.0)
	ap.add_argument("--friction-scale", type=float, default=1.0)
	ap.add_argument("--contact-dr", choices=("off", "wide", "hard"), default="off", help="MuJoCo only")
	ap.add_argument("--prior-offset-mm", type=float, default=0.0, help="ACT arms only")
	ap.add_argument("--prior-yaw-offset-deg", type=float, default=0.0, help="ACT arms only")
	ap.add_argument("--executor", choices=("legacy", "public"), default="legacy", help="segment executor (handoff.py)")
	ap.add_argument("--approach-scale", type=float, default=1.0, help="scripted arms: free-space approach time scale")
	a = ap.parse_args(argv)
	cond = {k: getattr(a, k) for k in DEFAULT_CONDITION}
	alias = dict(s.split("=", 1) for s in a.alias)
	if a.analyze_only is not None:
		arms = discover(a.analyze_only, alias)
		ref = a.reference or next(iter(arms))
		paired = write_tables(arms, ref, a.out)
		print(json.dumps({k: {x: v[x] for x in ("n", "lifted", "wins_vs_ref", "losses_vs_ref", "mcnemar_p")}
						  for k, v in paired["arms"].items()}, indent=2))  # fmt: skip
		return 0
	if not a.arms:
		ap.error("give at least one arm (or --analyze-only)")
	if a.seeds == "final" and not a.confirm_final:
		ap.error("--seeds final is the final test set: pass --confirm-final once the model choice is made")
	names = [n for n, _ in a.arms]
	if len(set(names)) != len(names):
		ap.error("arm names must be unique")
	dirs = [arm_dir_name(c, cond) for _, c in a.arms]
	if len(set(dirs)) != len(dirs):
		ap.error("two arms would write the same eval directory (same checkpoint dir/name)")
	seeds = SEED_SETS[a.seeds]
	if a.limit is not None:
		seeds = seeds[: a.limit]
	a.out.mkdir(parents=True, exist_ok=True)
	(a.out / "protocol.json").write_text(
		json.dumps(
			{
				"seeds": a.seeds,
				"seed0": seeds.start,
				"n": len(seeds),
				"flags": condition_flags(cond),
				"condition": cond,
				"arms": {n: (None if c is None else str(c)) for n, c in a.arms},
				"git_commit": git_commit(),
			},
			indent=2,
		),
		encoding="utf-8",
	)
	for name, ckpt in a.arms:
		cmd = [sys.executable, str(EVAL), "--out", str(a.out), "--seed0", str(seeds.start), "--n", str(len(seeds))]
		cmd += condition_flags(cond)
		cmd += ["--ckpt", str(ckpt), "--skip-scripted"] if ckpt is not None else []
		print(f"[g0p] {name}: {' '.join(cmd)}", flush=True)
		if not a.dry_run:
			subprocess.run(cmd, cwd=ROOT, check=True)
	if a.dry_run:
		return 0
	arms = {n: load_arm(a.out / d) for (n, _), d in zip(a.arms, dirs, strict=True)}
	paired = write_tables(arms, a.reference or names[0], a.out)
	for n, v in paired["arms"].items():
		print(f"[g0p] {n}: {v['lifted']}/{v['n']}  vs {paired['reference']}: +{v['wins_vs_ref']} -{v['losses_vs_ref']}"
			  f" p={v['mcnemar_p']:.4f}  {v['failures']}")  # fmt: skip
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
