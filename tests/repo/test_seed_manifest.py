"""The published seed lists match the files they describe, and training never shares a layout with an evaluation."""

from __future__ import annotations

import csv
import json
import re
import sys

import pytest
from repo_paths import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts/experiments"))
import rerun_round  # noqa: E402

MANIFEST = list(csv.DictReader((REPO_ROOT / "config/seeds/manifest.csv").open(encoding="utf-8", newline="")))
SMOLVLA = json.loads((REPO_ROOT / "config/seeds/smolvla_sort.json").read_text(encoding="utf-8"))["sets"]
SUITES = json.loads((REPO_ROOT / "config/agent_bench/v2/manifest.json").read_text(encoding="utf-8"))["suites"]


def seeds_of(row: dict) -> set[int] | None:
	"""Every layout seed of a manifest row; None for the detector sets, which are given as generator arguments."""
	if row["study"] == "SmolVLA sort":
		return set(SMOLVLA[row["name"].removeprefix("smolvla-")]["seeds"])
	if row["seeds"].startswith("--"):
		return None
	out: set[int] = set()
	for part in row["seeds"].split():
		first, _, last = part.partition("-")
		out |= set(range(int(first), int(last or first) + 1))
	return out


@pytest.mark.parametrize("row", MANIFEST, ids=lambda r: r["name"])
def test_row_matches_its_source(row):
	source = REPO_ROOT / row["source"]
	assert source.is_file()
	seeds = seeds_of(row)
	if seeds is None:
		return
	assert len(seeds) == int(row["n_layouts"])
	if row["study"] == "SmolVLA sort":
		listed = SMOLVLA[row["name"].removeprefix("smolvla-")]["seeds"]
		assert len(listed) == len(seeds)
		assert row["seeds"] == f"{min(seeds)}..{max(seeds)}"
	elif "failure_bank" in row["source"]:
		key = "bank_ids" if row["name"].startswith("failure bank") else "regression_ids"
		cases = json.loads(source.read_text(encoding="utf-8"))[key]
		assert seeds == {int(re.search(r"L(\d+)", case)[1]) for case in cases}
	elif row["source"].startswith(("config/agent_bench/v2/", "config/vla/")):
		raw = json.loads(source.read_text(encoding="utf-8-sig"))
		assert seeds == {case[0] for case in (raw["cases"] if isinstance(raw, dict) else raw)}


@pytest.mark.parametrize("study", ["ACT grasp", "SmolVLA sort", "early VLA student"])
def test_training_layouts_are_not_evaluated(study):
	rows = [r for r in MANIFEST if r["study"] == study]
	training = set().union(*(seeds_of(r) for r in rows if r["role"].startswith("training")))
	evaluation = set().union(*(seeds_of(r) for r in rows if not r["role"].startswith("training")))
	assert training and evaluation
	assert not training & evaluation


def test_rounds_use_registered_suites_and_full_commit_ids():
	for spec in rerun_round.ROUNDS.values():
		cases = SUITES[spec["suite"]]["cases"]
		assert spec["published"]["pairs"] == cases * len(spec["cameras"])
		assert all(re.fullmatch(r"[0-9a-f]{40}", spec[arm]) for arm in rerun_round.ARMS)
