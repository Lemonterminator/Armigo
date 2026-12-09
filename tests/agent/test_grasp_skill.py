"""The step-MCP ``grasp`` skill: a separate, backend-exchangeable grasp whose outcome is read from the sensors."""

import asyncio
import json

import pytest

pytest.importorskip("mujoco")
pytest.importorskip("cv2")
pytest.importorskip("mcp")

from digital_twin_armigo.agent import grasp_skill as gs
from digital_twin_armigo.agent import step_mcp as sm
from digital_twin_armigo.agent.twin_mujoco import ROOT

DETECTOR = ROOT / "results/agent-bench/sup-v7bot-local.json"
CASE = (600001, False, 5)


class FakeScorer:
	def threshold(self, camera):
		return 0.0

	def score(self, camera, image):
		return -1.0


def _service(tmp_path, profile):
	if not DETECTOR.is_file():
		pytest.skip("detector spec not present")
	return sm.StepService(tmp_path / profile, DETECTOR, profile, [CASE], scorer=FakeScorer())


def _payload(content):
	blocks = content[0] if isinstance(content, tuple) else content
	return json.loads(blocks[0].text)


def test_backend_registry():
	assert gs.grasp_backend("expert") is gs.GRASP_BACKENDS["expert"]
	with pytest.raises(ValueError, match="not available yet"):
		gs.grasp_backend("act")
	with pytest.raises(ValueError, match="must be one of"):
		gs.grasp_backend("nope")


@pytest.mark.parametrize("profile", sm.PROFILES)
def test_grasp_tool_lifts_the_brick_and_later_skills_do_not_grasp_again(tmp_path, profile):
	service = _service(tmp_path, profile)
	try:
		mcp = sm.create_step_mcp(service)

		async def run():
			from mcp.server.fastmcp.exceptions import ToolError

			case_id = _payload(await mcp.call_tool("list_cases", {}))["case_ids"][0]
			sid = _payload(await mcp.call_tool("start_session", {"case_id": case_id}))["session_id"]
			with pytest.raises(ToolError, match="not available yet"):
				await mcp.call_tool("grasp", {"session_id": sid, "backend": "act"})
			grasp = _payload(await mcp.call_tool("grasp", {"session_id": sid}))
			with pytest.raises(ToolError, match="already in the gripper"):
				await mcp.call_tool("grasp", {"session_id": sid})
			session = service.session(sid)
			grasps_before = sum(1 for e in session.trace.events if e["kind"] == "node" and e["node"] == "grasp")
			bottom = _payload(await mcp.call_tool("present_bottom", {"session_id": sid}))
			place = _payload(await mcp.call_tool("place", {"session_id": sid, "label": "normal"}))
			result = _payload(await mcp.call_tool("finish", {"session_id": sid}))
			return grasp, bottom, place, result, session, grasps_before

		grasp, bottom, place, result, session, grasps_before = asyncio.run(run())
	finally:
		service.close()
	if profile == "realistic":
		for payload in (grasp, bottom, place):
			sm.assert_sensor_only(payload)
	assert grasp["error"] is None and grasp["holding_brick"] and grasp["backend"] == "expert"
	assert grasp["session_state"]["holding_brick"] and grasp["session_state"]["node"] == "grasp"
	assert grasp["gripper_effort_frac"] > 0.0
	assert grasps_before == 1
	assert bottom["error"] is None and place["error"] is None
	# present_bottom and place found the brick held: neither perceived it on the table or grasped again.
	grasps = [e["node"] for e in session.trace.events if e["kind"] == "segment" and e["segment_kind"] == "grasp"]
	assert grasps == ["grasp"]
	if profile == "realistic":
		perceived = [e["node"] for e in session.trace.events if e["kind"] in ("brick_perceived", "wrist_fix")]
		assert perceived and set(perceived) == {"grasp"}
	assert result["result"]["agent_steps"] == 4  # prepare, grasp, present_bottom, place


def test_grasp_is_refused_after_the_brick_is_placed(tmp_path):
	service = _service(tmp_path, "omniscient")
	try:
		sid = service.run_sync(service.start, next(iter(service.cases)))["session_id"]
		s = service.session(sid)
		service.run_sync(s.grasp)
		service.run_sync(s.place, "normal")
		with pytest.raises(ValueError, match="already placed"):
			service.run_sync(s.grasp)
	finally:
		service.close()
