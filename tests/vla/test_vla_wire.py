"""Binary /predict transport (vla/wire.py): codec, HTTP round trip, and bitwise parity with the JSON transport."""

from __future__ import annotations

import http.client
import json
import os
import struct
import sys
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

import numpy as np
import pytest
from repo_paths import REPO_ROOT

if str(REPO_ROOT / "src") not in sys.path:
	sys.path.insert(0, str(REPO_ROOT / "src"))

from digital_twin_armigo.core.local_paths import local_path
from digital_twin_armigo.vla import wire
from digital_twin_armigo.vla.client_policy import RemoteChunkPredictor
from digital_twin_armigo.vla.contract import ACTION_DIM, STUDENT_CAMERAS
from digital_twin_armigo.vla.server import LocalChunkPredictor, VLAPolicyServer, validate_predict_payload
from digital_twin_armigo.vla.sort_carry import SORT_TRANSPORT_ENV, make_sort_remote_predictor, make_sort_task

# Floats whose JSON text round trip is easy to get wrong: the binary path must give the very same values.
_TRICKY = np.array([0.1, -0.0, 1e-300, 5e-324, 2.0**-1074 * 3, 1.0 / 3.0, 123456789.123456789, -2.5e17])


def _frames(seed: int) -> dict[str, np.ndarray]:
	rng = np.random.default_rng(seed)
	return {
		"top_rgb_v2": rng.integers(0, 256, size=(416, 512, 3), dtype=np.uint8),
		"top_depth_v2": rng.integers(0, 256, size=(416, 512, 3), dtype=np.uint8),
		"wrist": rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8),
	}


def _sort_payload(seed: int = 0, **extra: Any) -> dict[str, Any]:
	rng = np.random.default_rng(seed + 1000)
	return {
		**_frames(seed),
		"q_t": rng.standard_normal(6).astype(np.float32),
		"q_prev": rng.standard_normal(6).astype(np.float32),
		"prev_action": rng.standard_normal(6).astype(np.float32),
		"gripper_cmd": 0.0612345678901,
		"task": make_sort_task("green"),
		"segment_frame": 7,
		**extra,
	}


# --- codec ---------------------------------------------------------------------------------------------------------


def test_pack_unpack_roundtrip_dtypes_shapes_and_fields():
	base = np.arange(24, dtype=np.float64).reshape(4, 6)
	msg = {
		"img": np.random.default_rng(0).integers(0, 256, size=(5, 7, 3), dtype=np.uint8),
		"f32": np.linspace(-1, 1, 11, dtype=np.float32),
		"f64": _TRICKY,
		"i64": np.array([-(2**62), 0, 2**62], dtype=np.int64),
		"scalar": np.array(3.5),  # 0-d stays 0-d
		"empty": np.zeros((0, 6), dtype=np.float32),
		"strided": base[:, ::2],  # non-contiguous input
		"big_endian": np.array([1.5, -2.25], dtype=">f8"),
		"task": {"kind": "sort", "instruction": "put it on the green plate"},
		"segment_frame": 12,
		"none": None,
	}
	body = wire.pack(msg)
	assert body[:4] == wire.MAGIC
	out = wire.unpack(body)
	assert set(out) == set(msg)
	for k, v in msg.items():
		if isinstance(v, np.ndarray):
			assert out[k].shape == v.shape and out[k].dtype.kind == v.dtype.kind, k
			assert np.array_equal(out[k], v), k
			assert out[k].tobytes() == np.asarray(v, dtype=out[k].dtype).tobytes(), k  # bit for bit (-0.0, subnormals)
		else:
			assert out[k] == v, k
	# every blob 64-byte aligned inside the message
	header_len = struct.unpack_from("<I", body, 4)[0]
	start = 8 + header_len + ((-(8 + header_len)) % wire.ALIGN)
	assert start % wire.ALIGN == 0
	assert all(spec["offset"] % wire.ALIGN == 0 for spec in json.loads(body[8 : 8 + header_len])["arrays"].values())


def test_unpack_views_are_writable_only_from_bytearray():
	body = wire.pack({"a": np.arange(4, dtype=np.float32)})
	assert not wire.unpack(body)["a"].flags.writeable
	view = wire.unpack(bytearray(body))["a"]
	assert view.flags.writeable
	view[0] = 9.0


def test_pack_rejects_object_and_bool_arrays():
	with pytest.raises(TypeError):
		wire.pack({"x": np.array([object()], dtype=object)})
	with pytest.raises(TypeError):
		wire.pack({"x": np.array([True, False])})


def _forge(header: Mapping[str, Any], blob: bytes = b"") -> bytes:
	h = json.dumps(header).encode()
	pre = struct.pack("<4sI", wire.MAGIC, len(h)) + h
	return pre + bytes((-len(pre)) % wire.ALIGN) + blob


@pytest.mark.parametrize(
	("body", "match"),
	[
		(b"AV", "shorter"),
		(b"XXXX" + struct.pack("<I", 2) + b"{}", "magic"),
		(struct.pack("<4sI", wire.MAGIC, 999) + b"{}", "header length"),
		(_forge({"payload": [], "arrays": {}}), "payload"),
		(
			_forge(
				{"payload": {}, "arrays": {"a": {"dtype": "|O", "shape": [1], "offset": 0, "nbytes": 8}}}, bytes(64)
			),
			"not allowed",
		),
		(
			_forge(
				{"payload": {}, "arrays": {"a": {"dtype": "<f8", "shape": [2], "offset": 0, "nbytes": 8}}}, bytes(64)
			),
			"inconsistent",
		),
		(
			_forge(
				{"payload": {}, "arrays": {"a": {"dtype": "<f8", "shape": [16], "offset": 0, "nbytes": 128}}}, bytes(64)
			),
			"past the end",
		),
		(
			_forge(
				{"payload": {}, "arrays": {"a": {"dtype": "<f8", "shape": [1], "offset": -8, "nbytes": 8}}}, bytes(64)
			),
			"inconsistent",
		),
		(
			_forge(
				{"payload": {"a": 1}, "arrays": {"a": {"dtype": "|u1", "shape": [1], "offset": 0, "nbytes": 1}}},
				bytes(64),
			),
			"both",
		),
		(_forge({"payload": {}, "arrays": {"a": {"dtype": "<f8"}}}), "malformed"),
	],
)
def test_unpack_rejects_malformed_messages(body: bytes, match: str):
	with pytest.raises(ValueError, match=match):
		wire.unpack(body)


def test_response_roundtrip_matches_json_text_roundtrip_bitwise():
	acts = np.random.default_rng(3).standard_normal((50, ACTION_DIM))
	acts[0, : len(_TRICKY[:6])] = _TRICKY[:6]
	result = {
		"actions": acts.tolist(),
		"end_step_probs": np.full(52, 1.0 / 52).tolist(),
		"predicted_end_step": 0,
		"latency_ms": 12.25,
		"pooled_prefix": np.random.default_rng(4).standard_normal(960).astype(np.float32).astype(np.float64).tolist(),
		"batch_size": 1,
	}
	via_json = json.loads(json.dumps(result, allow_nan=False))
	via_bin = wire.unpack_response(wire.pack_response(result))
	assert via_bin == via_json
	assert np.asarray(via_bin["actions"]).tobytes() == np.asarray(via_json["actions"]).tobytes()
	arrays = wire.unpack_response(wire.pack_response(result), as_lists=False)
	assert arrays["actions"].dtype == np.float64 and arrays["actions"].shape == (50, ACTION_DIM)


# --- HTTP: generic RemoteChunkPredictor ------------------------------------------------------------------------------


class _InputEchoModel:
	"""Numpy model whose outputs depend on every input bit, recording what it was given."""

	def __init__(self, horizon: int = 9) -> None:
		self.horizon = horizon
		self.family = "smolvla"
		self.calls: list[dict[str, np.ndarray]] = []

	def predict_chunk(self, batch: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
		self.calls.append({k: np.array(batch[k]) for k in (*STUDENT_CAMERAS, "observation.state")})
		s = float(np.asarray(batch["observation.state"], dtype=np.float64).sum())
		img = sum(float(np.asarray(batch[k], dtype=np.float64)[0, :, ::37, ::41].sum()) for k in STUDENT_CAMERAS)
		acts = (
			np.arange(self.horizon * ACTION_DIM, dtype=np.float64).reshape(1, self.horizon, ACTION_DIM) / 7.0
		) * s + img / 3.0
		probs = np.full((1, self.horizon + 2), 1.0 / (self.horizon + 2))
		return acts, probs


def test_remote_predictor_binary_equals_json_bitwise():
	model = _InputEchoModel()
	local = LocalChunkPredictor(model)
	payload = _sort_payload(5)
	with VLAPolicyServer(local, host="127.0.0.1", port=0) as srv:
		with (
			RemoteChunkPredictor(srv.url, image_encoding="raw") as rj,
			RemoteChunkPredictor(srv.url, transport="binary") as rb,
		):
			res_j = rj.predict(payload)
			res_b = rb.predict(payload)
			assert rb.health()["status"] == "ok"  # GET stays JSON
	assert model.calls[0].keys() == model.calls[1].keys()
	for k in model.calls[0]:
		assert model.calls[0][k].tobytes() == model.calls[1][k].tobytes(), k
	res_j.pop("latency_ms")
	res_b.pop("latency_ms")
	assert res_b == res_j
	assert np.asarray(res_b["actions"]).tobytes() == np.asarray(res_j["actions"]).tobytes()


def test_remote_predictor_rejects_unknown_transport():
	with pytest.raises(ValueError, match="transport"):
		RemoteChunkPredictor("http://127.0.0.1:1", transport="shm")


# --- HTTP: sort predictor (the SmolVLA sort server's payload, incl. noise fields) ------------------------------------


class _SortEchoPredictor:
	"""Stand-in for SortChunkPredictor: the same validate call, outputs derived from all inputs at full precision."""

	horizon = 50

	def __init__(self) -> None:
		self.prepared: list[dict[str, Any]] = []

	def health(self) -> dict[str, Any]:
		return {"status": "ok", "family": "smolvla", "horizon": self.horizon}

	def predict(self, payload: Mapping[str, Any]) -> dict[str, Any]:
		prepared = validate_predict_payload(payload, zero_bowl=True, input_contract="v3", uint8_images=True)
		extras = {k: payload.get(k) for k in ("noise_seed", "zero_flow_noise", "return_features")}
		lat = payload.get("noise_latent")
		extras["noise_latent"] = None if lat is None else np.asarray(lat, dtype=np.float32)
		self.prepared.append({**prepared, **extras})
		s = prepared["state"].astype(np.float64)
		img = np.concatenate([a.reshape(-1)[::997].astype(np.float64) for a in prepared["images"].values()])
		acts = np.outer(np.linspace(-1.0, 1.0, self.horizon), s[:ACTION_DIM]) / 3.0 + img[: self.horizon, None] * 1e-3
		probs = np.exp(-np.arange(self.horizon + 2) / 9.0)
		out = {
			"actions": acts.tolist(),
			"end_step_probs": (probs / probs.sum()).tolist(),
			"predicted_end_step": 0,
			"latency_ms": 0.0,
		}
		if payload.get("return_features"):
			out["pooled_prefix"] = (img[:960] / 255.0).tolist()
		return out


@pytest.mark.parametrize(
	"extra",
	[
		{"noise_seed": 123},
		{"zero_flow_noise": True},
		{
			"noise_seed": 7,
			"noise_latent": np.random.default_rng(9).standard_normal((50, 4)).astype(np.float32),
			"return_features": True,
		},
	],
)
def test_sort_remote_predictor_binary_equals_json_bitwise(extra: dict[str, Any]):
	pred = _SortEchoPredictor()
	payload = _sort_payload(11, **extra)
	with VLAPolicyServer(pred, host="127.0.0.1", port=0) as srv:
		with (
			make_sort_remote_predictor(srv.url, transport="json") as pj,
			make_sort_remote_predictor(srv.url, transport="binary") as pb,
		):
			assert (pj.transport, pb.transport) == ("json", "binary")
			res_j = pj.predict(payload)
			res_b = pb.predict(payload)
	pj_in, pb_in = pred.prepared
	for cam in pj_in["images"]:
		assert pj_in["images"][cam].tobytes() == pb_in["images"][cam].tobytes(), cam
	assert pj_in["state"].tobytes() == pb_in["state"].tobytes()
	for k in ("task", "segment_frame", "noise_seed", "zero_flow_noise", "return_features"):
		assert pj_in[k] == pb_in[k], k
	if extra.get("noise_latent") is None:
		assert pb_in["noise_latent"] is None
	else:
		assert pj_in["noise_latent"].tobytes() == pb_in["noise_latent"].tobytes()
	assert res_b == res_j
	assert ("pooled_prefix" in res_b) == bool(extra.get("return_features"))


def test_sort_transport_env_opt_in(monkeypatch: pytest.MonkeyPatch):
	monkeypatch.delenv(SORT_TRANSPORT_ENV, raising=False)
	assert make_sort_remote_predictor("http://127.0.0.1:1").transport == "json"
	monkeypatch.setenv(SORT_TRANSPORT_ENV, "Binary")
	assert make_sort_remote_predictor("http://127.0.0.1:1").transport == "binary"
	assert make_sort_remote_predictor("http://127.0.0.1:1", transport="json").transport == "json"  # argument wins
	monkeypatch.setenv(SORT_TRANSPORT_ENV, "carrier-pigeon")
	with pytest.raises(ValueError, match="transport"):
		make_sort_remote_predictor("http://127.0.0.1:1")


def test_binary_validation_errors_reach_the_client_as_json():
	pred = _SortEchoPredictor()
	with VLAPolicyServer(pred, host="127.0.0.1", port=0) as srv:
		with RemoteChunkPredictor(srv.url, transport="binary") as rb:
			bad = _sort_payload(1)
			bad["wrist"] = bad["wrist"][:, :320]  # wrong shape: same validation as JSON
			with pytest.raises(RuntimeError, match="HTTP 400.*wrist shape"):
				rb.predict(bad)
			leak = {**_sort_payload(1), "front": np.zeros((480, 640, 3), np.uint8)}
			with pytest.raises(RuntimeError, match="HTTP 400.*forbidden camera"):
				rb._request_binary("/predict", leak)
		# Malformed binary bodies are rejected before the predictor runs.
		u = urlsplit(srv.url)
		for body in (b"garbage-body", wire.pack({"x": np.zeros(3)})[:-60]):
			conn = http.client.HTTPConnection(u.hostname, u.port, timeout=5)
			conn.request("POST", "/predict", body=body, headers={"Content-Type": wire.BINARY_CONTENT_TYPE})
			resp = conn.getresponse()
			assert resp.status == 400 and resp.getheader("Content-Type") == "application/json"
			assert "invalid binary payload" in json.loads(resp.read())["error"]
			conn.close()
	assert pred.prepared == []


# --- real SmolVLA sort server (opt-in: ARMIGO_GPU_TESTS=1, P0 checkpoint, lerobot-cuda env) ------------------------

_P0 = local_path("scratch", "smolvla-sort-2026-12-02/bc_v3/bc_base_train512_10k/last")
_LEROBOT_PY = local_path("lerobot_python")


@pytest.mark.skipif(
	os.environ.get("ARMIGO_GPU_TESTS") != "1" or not _P0.is_dir() or not _LEROBOT_PY.is_file(),
	reason="real-server transport parity is opt-in (ARMIGO_GPU_TESTS=1)",
)
def test_p0_sort_server_binary_equals_json_bitwise():
	from digital_twin_armigo.vla.sort_carry import managed_sort_policy_server

	lat = np.random.default_rng(2).standard_normal((50, 6)).astype(np.float32)
	cases = [
		{"noise_seed": 11},
		{"noise_seed": 12, "return_features": True},
		{"zero_flow_noise": True},
		{"noise_seed": 13, "noise_latent": lat},
	]
	with (
		managed_sort_policy_server(
			ckpt=_P0, lerobot_python=_LEROBOT_PY, extra_args=["--cuda-graph"], startup_timeout_s=300
		) as url,
		make_sort_remote_predictor(url, transport="json") as pj,
		make_sort_remote_predictor(url, transport="binary") as pb,
	):
		for i, extra in enumerate(cases):
			p = _sort_payload(20 + i, **extra)
			res_j, res_b = pj.predict(p), pb.predict(p)
			for k in ("actions", "end_step_probs", "pooled_prefix"):
				assert (k in res_j) == (k in res_b), k
				if k in res_j:
					assert np.asarray(res_b[k]).tobytes() == np.asarray(res_j[k]).tobytes(), (i, k)
			assert res_b["predicted_end_step"] == res_j["predicted_end_step"]
