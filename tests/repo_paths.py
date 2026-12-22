"""Repository paths for tests, independent of how deep a test file sits under tests/."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
DATA_DIR = TESTS_DIR / "data"

# The last digits of floating-point results depend on the platform's math library, and a contact simulation turns them
# into visible differences.
needs_windows_reference = pytest.mark.skipif(
	sys.platform != "win32", reason="the exact reference values were recorded on Windows"
)
