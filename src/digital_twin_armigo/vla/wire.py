"""Binary ``/predict`` transport: raw ndarray buffers behind a small JSON header (numpy only, no torch).

The JSON transport base64-encodes ~2.2 MB of uint8 camera frames per call and parses them back out of a ~2.9 MB
JSON string: about 13 of the ~15 ms per-call overhead of a batch-1 request (docs/vla/SMOLVLA_TRANSPORT_RESULT_2026-12-09.md).
This format carries every ndarray of the payload as raw bytes instead.

Message layout (requests and responses alike)::

    b"AVF1" | u32 LE header length | header JSON (utf-8) | zero padding to 64 B | array blobs (each 64 B aligned)

The header is ``{"payload": {...JSON-able fields...}, "arrays": {key: {"dtype", "shape", "offset", "nbytes"}}}``,
``offset`` counted from the start of the blob section. Unpacking puts each array back into the payload under its key,
so a server sees the same mapping as from the JSON path, with ``np.ndarray`` in place of the encoded images
(``decode_image`` accepts arrays as is) and ``validate_predict_payload`` runs unchanged.

Only plain little-endian numeric dtypes are accepted (no object / pickle), and every array must lie inside the body.
"""

from __future__ import annotations

import json
import struct
from collections.abc import Mapping
from typing import Any

import numpy as np

BINARY_CONTENT_TYPE = "application/x-armigo-arrays"
MAGIC = b"AVF1"
ALIGN = 64
_HEAD = struct.Struct("<4sI")
_ALLOWED_DTYPES = frozenset({"|u1", "|i1", "<u2", "<i2", "<u4", "<i4", "<i8", "<f4", "<f8"})
MAX_HEADER_BYTES = 1 << 20

# Response fields carried as float64 arrays on the binary path (lists of floats on the JSON path).
RESPONSE_ARRAY_KEYS: tuple[str, ...] = ("actions", "end_step_probs", "pooled_prefix")


def _pad(n: int) -> int:
	return (-n) % ALIGN


def pack(payload: Mapping[str, Any]) -> bytes:
	"""Pack a mapping into one binary message: top-level ``np.ndarray`` values become raw blobs, the rest JSON."""
	fields: dict[str, Any] = {}
	arrays: dict[str, dict[str, Any]] = {}
	blobs: list[memoryview] = []
	offset = 0
	for key, value in payload.items():
		if not isinstance(value, np.ndarray):
			fields[key] = value
			continue
		dt = value.dtype.newbyteorder("<") if value.dtype.byteorder == ">" else value.dtype
		if dt.str not in _ALLOWED_DTYPES:
			raise TypeError(f"array {key!r}: dtype {value.dtype} not supported on the binary transport")
		arr = value.astype(dt, order="C", copy=False)  # keeps 0-d shapes (np.ascontiguousarray would not)
		arrays[key] = {"dtype": dt.str, "shape": list(arr.shape), "offset": offset, "nbytes": int(arr.nbytes)}
		blobs.append(memoryview(arr.reshape(-1).view(np.uint8)))
		pad = _pad(arr.nbytes)
		if pad:
			blobs.append(memoryview(bytes(pad)))
		offset += arr.nbytes + pad
	header = json.dumps({"payload": fields, "arrays": arrays}, allow_nan=False, separators=(",", ":")).encode("utf-8")
	prefix_len = _HEAD.size + len(header)
	parts: list[Any] = [_HEAD.pack(MAGIC, len(header)), header, bytes(_pad(prefix_len)), *blobs]
	return b"".join(parts)


def unpack(body: bytes | bytearray | memoryview) -> dict[str, Any]:
	"""Inverse of :func:`pack`. Arrays are zero-copy views into ``body`` (writable iff ``body`` is a bytearray)."""
	mv = memoryview(body)
	if mv.nbytes < _HEAD.size:
		raise ValueError("binary message shorter than its header")
	magic, header_len = _HEAD.unpack_from(mv, 0)
	if magic != MAGIC:
		raise ValueError(f"bad binary message magic {bytes(magic)!r}")
	if header_len > MAX_HEADER_BYTES or _HEAD.size + header_len > mv.nbytes:
		raise ValueError(f"binary header length {header_len} out of range")
	header = json.loads(bytes(mv[_HEAD.size : _HEAD.size + header_len]).decode("utf-8"))
	if (
		not isinstance(header, dict)
		or not isinstance(header.get("payload"), dict)
		or not isinstance(header.get("arrays", {}), dict)
	):
		raise ValueError("binary header must be {'payload': {...}, 'arrays': {...}}")
	prefix_len = _HEAD.size + header_len
	blob_start = prefix_len + _pad(prefix_len)
	out: dict[str, Any] = dict(header["payload"])
	for key, spec in header.get("arrays", {}).items():
		if key in out:
			raise ValueError(f"key {key!r} is both a JSON field and an array")
		try:
			dtype = np.dtype(str(spec["dtype"]))
			shape = tuple(int(s) for s in spec["shape"])
			offset, nbytes = int(spec["offset"]), int(spec["nbytes"])
		except (KeyError, TypeError, ValueError) as exc:
			raise ValueError(f"array {key!r}: malformed spec {spec!r}") from exc
		if dtype.str not in _ALLOWED_DTYPES:
			raise ValueError(f"array {key!r}: dtype {dtype} not allowed")
		if any(s < 0 for s in shape) or offset < 0 or nbytes != int(np.prod(shape, dtype=np.int64)) * dtype.itemsize:
			raise ValueError(f"array {key!r}: shape {shape} / nbytes {nbytes} / offset {offset} inconsistent")
		start = blob_start + offset
		if start + nbytes > mv.nbytes:
			raise ValueError(f"array {key!r} runs past the end of the message")
		out[key] = np.frombuffer(mv, dtype=dtype, count=nbytes // dtype.itemsize, offset=start).reshape(shape)
	return out


def pack_response(result: Mapping[str, Any]) -> bytes:
	"""Pack a ``predict`` result; :data:`RESPONSE_ARRAY_KEYS` (lists or arrays) travel as float64 blobs."""
	msg = {
		k: (np.asarray(v, dtype=np.float64) if k in RESPONSE_ARRAY_KEYS and v is not None else v)
		for k, v in result.items()
	}
	return pack(msg)


def unpack_response(body: bytes | bytearray | memoryview, *, as_lists: bool = True) -> dict[str, Any]:
	"""Inverse of :func:`pack_response`. ``as_lists`` returns the arrays as nested lists, exactly like the JSON path."""
	out = unpack(body)
	if as_lists:
		for k in RESPONSE_ARRAY_KEYS:
			if isinstance(out.get(k), np.ndarray):
				out[k] = out[k].tolist()
	return out
