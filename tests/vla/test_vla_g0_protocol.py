"""Frozen G0 protocol (scripts/vla/eval_g0_protocol.py): fixed flags, seed sets, per-seed tables, exact McNemar."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest
from repo_paths import REPO_ROOT

from digital_twin_armigo.vla.eval_seeds import FINAL_TEST_SEEDS, G0_SEEDS, SEED_SETS

_PATH = REPO_ROOT / "scripts" / "vla" / "eval_g0_protocol.py"
_spec = importlib.util.spec_from_file_location("eval_g0_protocol_under_test", _PATH)
g0p = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = g0p
_spec.loader.exec_module(g0p)


def _write_arm(root: Path, name: str, outcomes: dict[int, str | None]) -> None:
	d = root / name
	d.mkdir(parents=True)
	with (d / "results.jsonl").open("w", encoding="utf-8") as fh:
		for seed, fail in outcomes.items():
			row = {"case": [seed, True, 0, {}], "lifted": fail is None, "aborted": fail, "error": None}
			fh.write(json.dumps(row) + "\n")


def test_mcnemar_exact_matches_known_values():
	assert g0p.mcnemar_exact(0, 0) == 1.0
	assert g0p.mcnemar_exact(22, 4) == pytest.approx(0.000534, abs=2e-6)  # B -> r1 in the round summary
	assert g0p.mcnemar_exact(12, 0) == pytest.approx(2 / 2**12)
	assert g0p.mcnemar_exact(5, 9) == g0p.mcnemar_exact(9, 5) == pytest.approx(0.4240, abs=1e-4)


def test_protocol_flags_are_the_g0_protocol():
	f = list(g0p.PROTOCOL_FLAGS)
	pairs = dict(zip(f[::2], f[1::2], strict=False))
	assert "--drift-alarm" in f
	assert f[f.index("--cameras") + 1] == "drift" and f[f.index("--localise") + 1] == "vote"
	assert f[f.index("--replan-interval") + 1] == "50" and f[f.index("--precision") + 1] == "fp32"
	assert f[f.index("--prior-source") + 1] == "perceived"
	assert pairs  # flags parse as an argv
	assert SEED_SETS["g0"] == G0_SEEDS and SEED_SETS["final"] == FINAL_TEST_SEEDS


def test_final_seed_set_needs_confirmation(tmp_path):
	with pytest.raises(SystemExit):
		g0p.main(["--seeds", "final", "--out", str(tmp_path), "--dry-run", "scripted"])
	assert g0p.main(["--seeds", "final", "--confirm-final", "--out", str(tmp_path), "--dry-run", "scripted"]) == 0
	proto = json.loads((tmp_path / "protocol.json").read_text(encoding="utf-8"))
	assert proto["seed0"] == 8100001 and proto["n"] == 400


def test_dry_run_commands_use_the_fixed_flags(tmp_path, capsys):
	assert g0p.main(["--out", str(tmp_path), "--dry-run", "scripted", "r1=F:/x/r1/iter-0060"]) == 0
	lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("[g0p]")]
	assert len(lines) == 2
	assert "--skip-scripted" not in lines[0] and "--ckpt" not in lines[0]
	assert "--ckpt" in lines[1] and "--skip-scripted" in lines[1]
	for ln in lines:
		assert " ".join(g0p.PROTOCOL_FLAGS) in ln and "--seed0 5100001 --n 200" in ln
	assert g0p.arm_dir_name(Path("F:/x/r1/iter-0060")) == "act-r1-iter-0060-vote-alarm-r50-fp32"


def test_bad_arms_are_rejected(tmp_path):
	with pytest.raises(SystemExit):
		g0p.main(["--out", str(tmp_path), "--dry-run", "nonsense"])
	with pytest.raises(SystemExit):  # same checkpoint twice: same eval directory
		g0p.main(["--out", str(tmp_path), "--dry-run", "a=F:/x/r1/iter-1", "b=F:/x/r1/iter-1"])


def test_analyze_only_merges_seed_sets_and_pairs_per_seed(tmp_path):
	s1, s2 = tmp_path / "set1", tmp_path / "set2"
	_write_arm(s1, "scripted-vote-alarm", {1: None, 2: None, 3: "BRICK_LOST"})
	_write_arm(s1, "act-r1-iter-0060-vote-alarm-r50-fp32", {1: None, 2: "no_clamp", 3: None})
	_write_arm(s2, "scripted-vote-alarm", {11: None, 12: None})
	_write_arm(s2, "act-r1-iter-0060-vote-alarm-r50-fp32", {11: "BRICK_LOST", 12: None})
	out = tmp_path / "table"
	argv = ["--out", str(out), "--analyze-only", str(s1), str(s2), "--alias", "scripted-vote-alarm=script"]
	argv += ["--alias", "act-r1-iter-0060-vote-alarm-r50-fp32=r1", "--reference", "script"]
	assert g0p.main(argv) == 0
	paired = json.loads((out / "paired.json").read_text(encoding="utf-8"))
	r1 = paired["arms"]["r1"]
	assert (r1["n"], r1["lifted"], r1["wins_vs_ref"], r1["losses_vs_ref"]) == (5, 3, 1, 2)
	assert r1["win_seeds"] == [3] and r1["loss_seeds"] == [2, 11]
	assert r1["failures"] == {"BRICK_LOST": 1, "no_clamp": 1}
	with (out / "per_seed.csv").open(encoding="utf-8") as fh:
		rows = list(csv.DictReader(fh))
	assert [int(r["seed"]) for r in rows] == [1, 2, 3, 11, 12]
	assert rows[1]["r1_failure"] == "no_clamp" and rows[1]["script_lifted"] == "1"


def test_a_seed_evaluated_twice_is_an_error(tmp_path):
	_write_arm(tmp_path / "a", "scripted-vote-alarm", {1: None})
	_write_arm(tmp_path / "b", "scripted-vote-alarm", {1: "BRICK_LOST"})
	with pytest.raises(ValueError, match="twice"):
		g0p.discover([tmp_path / "a", tmp_path / "b"], {})


def test_robustness_condition_flags_and_arm_dirs(tmp_path, capsys):
	argv = ["--out", str(tmp_path), "--dry-run", "--engine", "isaac", "--cameras", "jitter_extrinsic"]
	argv += ["--friction-scale", "0.7", "--prior-offset-mm", "5", "--limit", "60", "scripted", "r1=F:/x/r1/iter-0060"]
	assert g0p.main(argv) == 0
	lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("[g0p]")]
	for ln in lines:
		assert "--cameras jitter_extrinsic" in ln and "--engine isaac" in ln and "--friction-scale 0.7" in ln
		assert "--n 60" in ln and "--mass-scale" not in ln  # defaults stay off the command line
	proto = json.loads((tmp_path / "protocol.json").read_text(encoding="utf-8"))
	assert proto["n"] == 60 and proto["condition"]["cameras"] == "jitter_extrinsic"
	cond = proto["condition"]
	assert g0p.arm_dir_name(None, cond) == "scripted-vote-alarm-isaac-f0.7"  # no prior offset on the scripted arm
	assert g0p.arm_dir_name(Path("F:/x/r1/iter-0060"), cond) == "act-r1-iter-0060-vote-alarm-r50-fp32-po5-isaac-f0.7"
	assert g0p.arm_dir_name(Path("F:/x/r1/iter-0060")) == "act-r1-iter-0060-vote-alarm-r50-fp32"


def test_isaac_cpu_physics_is_tagged_and_passed(tmp_path, capsys):
	argv = ["--out", str(tmp_path), "--dry-run", "--engine", "isaac", "--isaac-physics", "cpu", "scripted"]
	assert g0p.main(argv) == 0
	ln = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("[g0p]"))
	assert "--engine isaac --isaac-physics cpu" in ln
	cond = json.loads((tmp_path / "protocol.json").read_text(encoding="utf-8"))["condition"]
	assert g0p.arm_dir_name(None, cond) == "scripted-vote-alarm-isaaccpu"
	assert g0p.arm_dir_name(Path("F:/x/r1/iter-0060"), cond) == "act-r1-iter-0060-vote-alarm-r50-fp32-isaaccpu"
