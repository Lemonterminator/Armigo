"""Shared constants for driver2b.py / run2b.py / gates.py (no heavy imports: the launcher reads it too).

Historical driver of the original round; scripts/experiments/rerun_round.py reruns the rounds from a public clone.
"""

import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("ROUND2B_ROOT", "data/runs/v2_r2"))
ROOT1 = Path(os.environ.get("ARMIGO_RUNS", "data/runs/v2"))  # round-1 rows
TAG = os.environ.get("ROUND2B_TAG", "round-02b-grasp-20261127-8902081")  # ROUND2B_*: tests only
R1 = "round-01-bowl-20261126-1a1ca84"
LOG_SUFFIX = "" if "ROUND2B_TAG" not in os.environ else "-" + TAG  # keeps test logs apart
OUT = ROOT / "reports" / TAG
SUITES = OUT / "suite-source"  # a test root needs a copy of the round's suite-source
CAMERAS = ("fixed", "recal", "drift")
HERE = Path(__file__).resolve().parent
PYTHON = Path(sys.executable)
DRIVER_LIB = HERE  # resume_loop.py

# Code under test per arm. The gates always score with the candidate checkout.
CHECKOUTS = {
	"candidate": Path(os.environ.get("ROUND2B_CANDIDATE", "../armigo-candidate")),  # 8902081 + suite registration
	"base": Path(os.environ.get("ROUND2B_BASE", "../armigo-base")),  # aa9eb45
}


def pythonpath(arm: str) -> str:
	co = CHECKOUTS[arm]
	return ";".join(str(p) for p in (co / "src", co / "scripts" / "experiments"))

GATES = "gates.py"
ROUND_SPEC = HERE.parents[2] / "config" / "experiments" / "loop" / "round_02b.json"  # bank, criteria, batches
