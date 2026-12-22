"""Executable repository invariants replacing unstructured prose rules (encodings, imports, seeds, contracts, links)."""

from __future__ import annotations

import ast
import importlib
import json
import re
import subprocess
import tomllib
from pathlib import Path
from typing import get_args

import pytest
from repo_paths import REPO_ROOT

from digital_twin_armigo.agent import step_mcp, student_rollout
from digital_twin_armigo.experiments import contract as exp_contract
from digital_twin_armigo.experiments import precursors, triage
from digital_twin_armigo.governance import pairs as gov_pairs
from digital_twin_armigo.governance import segments as gov_segments
from digital_twin_armigo.vla import contract as vla_contract
from digital_twin_armigo.vla import eval_seeds

REPO = REPO_ROOT

# Kept for reference if tightened later: legacy script-to-script imports.
_MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def _tracked_files() -> list[Path]:
	out = subprocess.check_output(["git", "ls-files"], cwd=REPO, text=True)
	return [REPO / line for line in out.splitlines() if line.strip()]


def _suite_seeds(path: Path) -> set[int]:
	data = json.loads(path.read_text(encoding="utf-8-sig"))
	rows = data["cases"] if isinstance(data, dict) else data
	return {int(r[0]) if isinstance(r, list) else int(r) for r in rows}


def test_tracked_text_files_utf8_no_bom_and_lf_configs():
	text_suffixes = {".py", ".md", ".toml", ".yml", ".yaml", ".sh", ".json"}
	bad_utf8: list[str] = []
	bad_lf: list[str] = []
	for path in _tracked_files():
		if not path.is_file() or path.suffix.lower() not in text_suffixes:
			continue
		rel = path.relative_to(REPO).as_posix()
		if rel.startswith("results/"):
			continue
		raw = path.read_bytes()
		if raw.startswith((b"\xff\xfe", b"\xfe\xff")) or b"\x00" in raw:
			bad_utf8.append(f"{rel} (UTF-16/NUL)")
			continue
		try:
			raw.decode("utf-8")
		except UnicodeDecodeError as exc:
			bad_utf8.append(f"{rel} ({exc})")
		is_lf_cfg = path.suffix == ".sh" or (rel.startswith("config/agent_bench/v2/") and path.suffix == ".json")
		if is_lf_cfg and b"\r\n" in raw:
			bad_lf.append(rel)
	assert not bad_utf8, f"Non-UTF8 / UTF-16 text files: {bad_utf8}"
	assert not bad_lf, f"Files requiring LF endings contain CRLF: {bad_lf}"


def test_package_never_imports_scripts():
	src_violations: list[str] = []
	for path in sorted((REPO / "src").rglob("*.py")):
		tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
		rel = path.relative_to(REPO).as_posix()
		for node in ast.walk(tree):
			if isinstance(node, ast.Import):
				for alias in node.names:
					if alias.name == "scripts" or alias.name.startswith("scripts."):
						src_violations.append(f"{rel}:{node.lineno}: import {alias.name}")
			elif isinstance(node, ast.ImportFrom):
				mod = node.module or ""
				if mod == "scripts" or mod.startswith("scripts."):
					src_violations.append(f"{rel}:{node.lineno}: from {mod} import ...")
	assert not src_violations, f"Library modules must not import scripts: {src_violations}"

	script_violations: list[str] = []
	for path in sorted((REPO / "scripts").rglob("*.py")):
		rel = path.relative_to(REPO).as_posix()
		tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
		for node in ast.walk(tree):
			names = (
				[a.name for a in node.names]
				if isinstance(node, ast.Import)
				else ([node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
			)
			for mod in names:
				if mod == "scripts" or mod.startswith("scripts."):
					script_violations.append(f"{rel}:{node.lineno}: {mod}")
	assert not script_violations, f"Scripts must not import scripts.*: {script_violations}"


def test_scripts_root_holds_no_files():
	loose = sorted(p.name for p in (REPO / "scripts").iterdir() if p.is_file())
	assert not loose, f"Scripts belong in an area folder under scripts/: {loose}"


def test_pyproject_entrypoints_and_wheel_assets_exist():
	data = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
	force_include = (
		data.get("tool", {})
		.get("hatch", {})
		.get("build", {})
		.get("targets", {})
		.get("wheel", {})
		.get("force-include", {})
	)
	for src_rel in force_include:
		assert (REPO / src_rel).exists(), f"Missing force-include asset: {src_rel}"

	for name, target in data.get("project", {}).get("scripts", {}).items():
		mod_name, attr = target.split(":", 1)
		try:
			mod = importlib.import_module(mod_name)
		except ImportError as exc:
			pytest.skip(f"optional dependency missing for {name} ({target}): {exc}")
		assert callable(getattr(mod, attr)), f"Entry point {name}={target} is not callable"


def test_seed_ranges_and_sealed_splits_disjoint():
	for name, rng in eval_seeds.SEED_SETS.items():
		assert len(rng) > 0, f"Empty SEED_SETS[{name!r}]"
		for seed in (rng.start, rng.stop - 1):
			assert eval_seeds.is_reserved(seed), f"SEED_SETS[{name!r}] seed {seed} missing from RESERVED_RANGES"
	if hasattr(eval_seeds, "PPO_FOLLOWUP_SEALED_SEEDS"):
		for seed in (eval_seeds.PPO_FOLLOWUP_SEALED_SEEDS.start, eval_seeds.PPO_FOLLOWUP_SEALED_SEEDS.stop - 1):
			assert seed in eval_seeds.FINAL_TEST_RANGE

	vla_train = _suite_seeds(REPO / "config/vla/train.json")
	vla_val = _suite_seeds(REPO / "config/vla/val.json")
	vla_test_raw = json.loads((REPO / "config/vla/test.json").read_text(encoding="utf-8-sig"))
	vla_test = _suite_seeds(REPO / "config/vla/test.json")
	assert vla_test_raw.get("sealed") is True
	assert not (vla_train & vla_val)
	assert not (vla_train & vla_test)
	assert not (vla_val & vla_test)
	assert not any(eval_seeds.is_reserved(s) for s in vla_train), "VLA train seeds overlap eval_seeds.RESERVED_RANGES"

	report = json.loads((REPO / "config/vla/report.json").read_text(encoding="utf-8"))
	assert len(vla_train) == report["splits"]["train"]["episodes"]
	assert len(vla_val) == report["splits"]["val"]["episodes"]
	assert len(vla_test) == report["splits"]["test"]["episodes"]

	sealed_paths = [
		REPO / "config/vla/test.json",
		REPO / "config/agent_bench/v2/p1_sealed.json",
		REPO / "config/agent_bench/v2/p2_sealed.json",
	]
	dev_paths = [
		REPO / "config/agent_bench/bench16.json",
		REPO / "config/agent_bench/dev4.json",
		REPO / "config/agent_bench/dev_suite_700001.json",
		REPO / "config/agent_bench/v2/p2_dev12.json",
		REPO / "config/agent_bench/v2/loop_01_96.json",
		REPO / "config/agent_bench/v2/loop_02_400.json",
		REPO / "config/vla/train.json",
		REPO / "config/vla/val.json",
	]
	sealed_seeds = set().union(*(_suite_seeds(p) for p in sealed_paths))
	for dev_p in dev_paths:
		overlap = sealed_seeds & _suite_seeds(dev_p)
		assert not overlap, f"Dev/train suite {dev_p.name} overlaps sealed seeds: {sorted(overlap)[:5]}"


def test_contract_types_anti_leakage_and_triage_consistency():
	type_pairs = (
		(exp_contract.Engine, exp_contract.ENGINES),
		(exp_contract.SensingMode, exp_contract.SENSING),
		(exp_contract.CameraCondition, exp_contract.CAMERA_CONDITIONS),
		(exp_contract.Strategy, exp_contract.STRATEGIES),
		(exp_contract.DetectorName, exp_contract.DETECTORS),
		(exp_contract.OraclePart, exp_contract.ORACLE_PARTS),
		(exp_contract.MotionVariant, exp_contract.MOTIONS),
		(exp_contract.EvidenceMode, exp_contract.EVIDENCE),
		(exp_contract.SegmenterMode, exp_contract.SEGMENTERS),
		(exp_contract.RunState, exp_contract.RUN_STATES),
	)
	for alias, const in type_pairs:
		assert get_args(alias) == const

	assert vla_contract.SEGMENT_KINDS_ORDER == tuple(student_rollout.SEGMENT_KINDS.keys())
	assert not (set(vla_contract.STUDENT_CAMERA_NAMES) & set(vla_contract.FORBIDDEN_CAMERA_NAMES))
	assert step_mcp.TRUTH_DIAGNOSTIC_KEYS <= step_mcp.SIMULATOR_KEYS
	for key in (
		"actual_cam_pos_err_mm",
		"actual_cam_axis_err_deg",
		"calibrated_on",
		"true_face_pixels_crop",
		"error_xy_mm",
		"error_yaw_deg",
	):
		assert key in step_mcp.SIMULATOR_KEYS

	assert set(triage.ROOT_CAUSE_TO_MECHANISM_COMPAT) == set(exp_contract.ROOT_CAUSES)
	for rc, mechs in triage.ROOT_CAUSE_TO_MECHANISM_COMPAT.items():
		assert set(mechs) <= set(precursors.MECHANISMS), (rc, mechs)
	for rc, mechs in precursors.RELEVANT.items():
		assert rc in exp_contract.ROOT_CAUSES
		assert set(mechs) <= set(precursors.MECHANISMS)


def test_markdown_relative_links_resolve():
	md_files = [p for p in (REPO / "README.md", REPO / "AGENTS.md", REPO / "CLAUDE.md") if p.is_file()]
	if (REPO / "docs").is_dir():
		md_files.extend(
			p
			for p in sorted((REPO / "docs").rglob("*.md"))
			if "superpowers/plans" not in p.as_posix() and "docs/vla/" not in p.as_posix()
		)
	broken: list[str] = []
	for md in md_files:
		try:
			text = md.read_text(encoding="utf-8")
		except UnicodeDecodeError:
			broken.append(f"{md.relative_to(REPO).as_posix()}: unreadable as UTF-8")
			continue
		for m in _MD_LINK_RE.finditer(text):
			raw_target = m.group(1).strip().split()[0]
			if raw_target.startswith(("http://", "https://", "#", "mailto:", "file://")):
				continue
			target_path = re.sub(r":\d+$", "", raw_target.split("#", 1)[0])
			if not target_path:
				continue
			resolved = (md.parent / target_path).resolve()
			if not resolved.exists():
				broken.append(f"{md.relative_to(REPO).as_posix()} -> {raw_target}")
	assert not broken, f"Broken relative markdown links: {broken}"


def test_ablation_failure_modes_enforced():
	# 1. Group-based realistic/truth sensing inference & fail-closed conflict detection
	assert gov_pairs.infer_sensing({"group": "realistic-fixed-B-v7bot"}) == "realistic"
	assert gov_pairs.infer_sensing({}, {"provenance": {"experiment": {"group": "truth-B-v7bot"}}}) == "truth"
	with pytest.raises(ValueError):
		gov_pairs.infer_sensing({"group": "realistic-fixed-B-v7bot", "sensing": "truth"})
	with pytest.raises(ValueError):
		gov_pairs.infer_sensing({})

	# 2. Sealed & reserved seeds combined guard
	assert gov_segments.is_reserved_or_sealed(3_900_001)
	assert gov_segments.is_reserved_or_sealed(5_100_005)
	assert gov_segments.is_reserved_or_sealed(8_100_005)
	assert not gov_segments.is_reserved_or_sealed(3_000_101)

	# 3. Canonical EventKind schema & event predicates (kind + legacy booleans)
	assert get_args(exp_contract.EventKind) == exp_contract.EVENT_KINDS
	assert exp_contract.is_oracle_event({"kind": "oracle_applied"})
	assert exp_contract.is_truth_fallback_event({"kind": "truth_fallback"})
	assert exp_contract.is_rewind_event({"kind": "rewind"})
	assert exp_contract.is_rewind_event({"kind": "rewound"})
	assert not exp_contract.is_oracle_event({"kind": "tool_call"})

	# 4. Recursive planner-diagnostic & forbidden-camera guards on nested episodes
	vla_contract.assert_no_forbidden_keys_recursive({"frames": [{"segment": {"kind": "lift", "bowl": "green"}}]})
	with pytest.raises(ValueError, match="target_q"):
		vla_contract.assert_no_forbidden_keys_recursive({"frames": [{"target_q": [0.0] * 6}]})
	with pytest.raises(ValueError, match="top_full"):
		vla_contract.assert_no_forbidden_keys_recursive({"images": {"top_full": "bad.mkv"}})


def _module_exists(dotted: str) -> bool:
	base = REPO / "src" / Path(*dotted.split("."))
	return base.with_suffix(".py").is_file() or (base / "__init__.py").is_file()


def _armigo_imports(path: Path):
	"""Yield (lineno, dotted module) for every absolute or relative import of digital_twin_armigo in ``path``."""
	tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
	src = REPO / "src"
	pkg = path.relative_to(src).parent.parts if path.is_relative_to(src) else ()
	for node in ast.walk(tree):
		if isinstance(node, ast.Import):
			for alias in node.names:
				if alias.name.split(".")[0] == "digital_twin_armigo":
					yield node.lineno, alias.name
		elif isinstance(node, ast.ImportFrom):
			if node.level == 0:
				parts = (node.module or "").split(".")
			elif pkg:
				parts = list(pkg[: len(pkg) - (node.level - 1)]) + (node.module.split(".") if node.module else [])
			else:
				continue
			if parts[0] != "digital_twin_armigo":
				continue
			mod = ".".join(parts)
			if node.module is None:
				for alias in node.names:
					sub = f"{mod}.{alias.name}"
					yield node.lineno, sub if _module_exists(sub) else mod
			else:
				yield node.lineno, mod


def test_package_imports_resolve():
	missing = [
		f"{path.relative_to(REPO).as_posix()}:{lineno}: {mod}"
		for top in ("src", "scripts", "tests")
		for path in sorted((REPO / top).rglob("*.py"))
		for lineno, mod in _armigo_imports(path)
		if not _module_exists(mod)
	]
	assert not missing, f"Imports of missing digital_twin_armigo modules: {missing}"


_LIB = REPO / "src" / "digital_twin_armigo"


def _internal_targets(path: Path):
	"""Yield the first-level digital_twin_armigo subpackages (or root modules) that a library file imports."""
	for _lineno, mod in _armigo_imports(path):
		parts = mod.split(".")
		if len(parts) > 1:
			yield parts[1]


def _assert_imports_only(pkg: str, allowed: set[str]) -> None:
	assert (_LIB / pkg / "__init__.py").is_file(), f"missing package digital_twin_armigo.{pkg}"
	bad = [
		f"{path.relative_to(REPO).as_posix()}: {target}"
		for path in sorted((_LIB / pkg).rglob("*.py"))
		for target in _internal_targets(path)
		if target not in allowed | {pkg}
	]
	assert not bad, f"digital_twin_armigo.{pkg} may import only {sorted(allowed)}: {bad}"


def test_core_imports_no_other_subpackage():
	_assert_imports_only("core", set())


def test_inspection_imports_only_core():
	_assert_imports_only("inspection", {"core"})


def test_no_machine_paths():
	"""Locations of one computer belong in ``core/local_paths.py``. Windows' own font folder is the only exception."""
	drive = re.compile(r"(?<![A-Za-z])[A-Z]:[/\\]+(?!Windows/Fonts)[A-Za-z_]")
	home = re.compile(r"[/\\](?:Users|home)[/\\]+\w+[/\\]")
	found = []
	for path in sorted([*(REPO_ROOT / "src").rglob("*"), *(REPO_ROOT / "scripts").rglob("*")]):
		if path.suffix not in {".py", ".sh", ".ps1", ".txt"} or path.name == "local_paths.py":
			continue
		for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
			if drive.search(line) or home.search(line):
				found.append(f"{path.relative_to(REPO_ROOT).as_posix()}:{n}: {line.strip()[:100]}")
	assert not found, found


def test_package_root_holds_only_init():
	extra = sorted(p.name for p in _LIB.glob("*.py") if p.name != "__init__.py")
	assert not extra, f"Only __init__.py may sit at the digital_twin_armigo root: {extra}"
