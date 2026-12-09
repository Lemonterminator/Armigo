"""DAgger start picking for the grasp-only ACT (scripts/vla/dagger_grasp_starts.py)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
from repo_paths import REPO_ROOT

ROOT = REPO_ROOT
_SPEC = importlib.util.spec_from_file_location("dagger_grasp_starts", ROOT / "scripts/vla/dagger_grasp_starts.py")
assert _SPEC is not None and _SPEC.loader is not None
dgs = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(dgs)


def _case(tmp: Path, seed: int, f0: int, n: int, close_at: int) -> Path:
	d = tmp / f"case-{seed}"
	(d / "branch-0").mkdir(parents=True)
	ev = [
		{"kind": "segment", "frame": f0, "id": 7, "segment_kind": "grasp"},
		{"kind": "segment_end", "frame": f0 + n, "id": 7, "segment_kind": "grasp"},
	]
	(d / "events.jsonl").write_text("\n".join(json.dumps(e) for e in ev) + "\n", encoding="utf-8")
	total = f0 + n + 20
	q = np.tile(np.arange(total, dtype=np.float64)[:, None], (1, 6))
	act = q.copy()
	act[:, 5] = 0.85
	act[f0 + close_at :, 5] = 0.2  # starts closing at segment frame close_at
	np.savez(d / "branch-0" / "actions.npz", state_f64=q, action_f64=act)
	return d


def test_picks_states_before_the_jaws_close(tmp_path):
	d = _case(tmp_path, 3010001, f0=100, n=120, close_at=90)
	starts, note = dgs.case_starts(d, 3010001)
	by_tag = {s["tag"]: s for s in starts}
	assert note["close_frame"] == 190
	assert by_tag["c"]["frame"] == 190 and by_tag["l"]["frame"] == 175 and by_tag["l2"]["frame"] == 160
	assert by_tag["m"]["frame"] == 145
	assert by_tag["c"]["q"][0] == 190.0  # the measured state at that frame
	assert all(s["segment_frame"] == s["frame"] - 100 for s in starts)


def test_skips_picks_near_the_segment_start(tmp_path):
	d = _case(tmp_path, 3010002, f0=50, n=60, close_at=20)
	starts, _ = dgs.case_starts(d, 3010002)
	# c at segment frame 20 and m at 10 stay; l (5) and l2 (-10) are inside the first 10 frames and dropped
	assert {(s["tag"], s["segment_frame"]) for s in starts} == {("c", 20), ("m", 10)}


def test_no_grasp_segment(tmp_path):
	d = tmp_path / "case-1"
	(d / "branch-0").mkdir(parents=True)
	(d / "events.jsonl").write_text(json.dumps({"kind": "segment", "segment_kind": "lift", "frame": 0}) + "\n")
	starts, note = dgs.case_starts(d, 1)
	assert starts == [] and note["skip"] == "no_grasp_segment"
