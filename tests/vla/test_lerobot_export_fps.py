"""The LeRobot export takes whole frame rates only (no lerobot needed)."""

from __future__ import annotations

import pytest

from digital_twin_armigo.vla.lerobot_export import whole_fps


def test_whole_frame_rates_pass():
	assert whole_fps({"fps": 10}) == 10
	assert whole_fps({"fps": 30.0}) == 30


@pytest.mark.parametrize("fps", [7.5, 0.5])
def test_fractional_frame_rate_is_refused(fps):
	with pytest.raises(ValueError, match="stride"):
		whole_fps({"fps": fps})
