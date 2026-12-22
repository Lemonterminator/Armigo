"""One arm of ``rerun_round.py``: the experiment runner of an old commit, with two paths taken from the environment.

The commits of the three rounds hold a fixed path to the detector's Python and know only the suites registered at the
time. This file sets both without touching the old source. The code sits at module level because the runner's worker
processes import this file again.
"""

from __future__ import annotations

import os
from pathlib import Path

from digital_twin_armigo import inspection_scorer
from digital_twin_armigo.experiments import runner

ARM = Path(os.environ["ARMIGO_ROUND_ARM"]).resolve()
if ARM not in Path(runner.__file__).resolve().parents:
	raise SystemExit(f"loaded {runner.__file__}, expected the code in {ARM}")
inspection_scorer.DEFAULT_ANOMALY_PYTHON = Path(os.environ["ARMIGO_ANOMALY_PYTHON"])
runner.SUITES = Path(os.environ["ARMIGO_ROUND_SUITES"])

if __name__ == "__main__":
	raise SystemExit(runner.main())
