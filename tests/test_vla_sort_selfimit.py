"""Self-imitation keep filter of sort_eval --record-episodes."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _load():
	spec = importlib.util.spec_from_file_location("sort_eval", ROOT / "scripts/vla/sort_eval.py")
	mod = importlib.util.module_from_spec(spec)
	assert spec.loader is not None
	spec.loader.exec_module(mod)
	return mod


def _pr(**kw):
	pr = {
		"success": True,
		"outcome": "ready_accepted",
		"brick_lost": False,
		"release": {"settled_in_target": True, "settled_plate": "green"},
		"recorded_ready_frame": 10,
		"recorded_rows": [{}] * 11,
	}
	pr.update(kw)
	return pr


def test_keep_filter():
	m = _load()
	assert m._keep_self_episode(_pr()) is None
	assert m._keep_self_episode(_pr(brick_lost=True)) == "drop"
	assert m._keep_self_episode(_pr(success=False, outcome="timeout")) == "fail:timeout"
	assert (
		m._keep_self_episode(_pr(release={"settled_in_target": False, "settled_plate": "pink"})) == "release_miss:pink"
	)
	assert m._keep_self_episode(_pr(recorded_ready_frame=None)) == "no_recording"
