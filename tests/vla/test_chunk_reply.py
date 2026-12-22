"""Policy replies are checked before the robot side uses them; one failed prefetch does not repeat."""

import numpy as np
import pytest

from digital_twin_armigo.vla.client_policy import check_chunk_reply


def reply(**changes):
	base = {"actions": np.zeros((4, 6)).tolist(), "end_step_probs": [0.0] * 5 + [1.0], "predicted_end_step": 5}
	return {**base, **changes}


def test_a_good_reply_passes_unchanged():
	r = reply(latency_ms=3.0)
	assert check_chunk_reply(r) is r


@pytest.mark.parametrize(
	"bad",
	[
		[],
		None,
		{},
		{k: v for k, v in reply().items() if k != "actions"},
		{k: v for k, v in reply().items() if k != "predicted_end_step"},
		reply(actions=[[float("nan")] * 6] * 4),
		reply(actions=[[float("inf")] * 6] * 4),
		reply(actions=[[0.0] * 5] * 4),
		reply(actions=[]),
		reply(actions="abc"),
		reply(actions=[[0.0] * 6, [0.0] * 5]),
		reply(end_step_probs=[0.0] * 3),
		reply(end_step_probs=[float("nan")] * 6),
		reply(predicted_end_step=9),
		reply(predicted_end_step=None),
	],
)
def test_a_broken_reply_is_a_value_error(bad):
	"""``ValueError`` is in POLICY_FAULTS, so the script takes over."""
	with pytest.raises(ValueError):
		check_chunk_reply(bad)
