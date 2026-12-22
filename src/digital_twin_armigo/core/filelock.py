"""A lock on a file that the operating system releases when its process ends, on Windows and POSIX."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from pathlib import Path


class LockBusy(OSError):
	"""Another process (or another handle of this one) holds the lock."""


@contextlib.contextmanager
def process_lock(path: Path) -> Iterator[None]:
	"""Hold the lock file ``path``, or raise :class:`LockBusy` at once when it is taken."""
	with path.open("a+b") as f:
		if os.name == "nt":
			import msvcrt

			f.seek(0)
			try:
				msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)  # locking past the end of an empty file is allowed
			except OSError as exc:
				raise LockBusy(f"{path} is held by another process") from exc
			try:
				yield
			finally:
				f.seek(0)
				msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
		else:
			import fcntl

			try:
				fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
			except OSError as exc:
				raise LockBusy(f"{path} is held by another process") from exc
			yield
