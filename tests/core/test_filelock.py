import subprocess
import sys

import pytest

from digital_twin_armigo.core.filelock import LockBusy, process_lock


def test_a_second_holder_is_refused_and_the_lock_is_free_afterwards(tmp_path):
	path = tmp_path / "x.lock"
	with process_lock(path), pytest.raises(LockBusy), process_lock(path):
		pass
	with process_lock(path):
		pass


def test_the_lock_of_a_dead_process_is_free(tmp_path):
	path = tmp_path / "x.lock"
	code = (
		"import os, pathlib, sys; from digital_twin_armigo.core.filelock import process_lock;"
		"c = process_lock(pathlib.Path(sys.argv[1])); c.__enter__(); print('held', flush=True); os._exit(1)"
	)
	out = subprocess.run([sys.executable, "-c", code, str(path)], capture_output=True, text=True, check=False)
	assert out.stdout.strip() == "held", out.stderr
	with process_lock(path):
		pass
