# SmolVLA sort server: binary frame transport (L1g), 2026-12-09

Follows [SMOLVLA_LATENCY_RESULT_2026-12-09.md](SMOLVLA_LATENCY_RESULT_2026-12-09.md). Once the model ran in a CUDA graph, about 14 ms of every batch-1 `/predict` call went to HTTP and JSON: 30–43 % of the round trip. This note covers the item "L1g: binary / shared-memory frame transport".
Data and scripts: `F:/armigo/scratch/transport-2026-12-09`.

## Where the 14 ms went (JSON path, no model)

The request carries three uint8 frames: 416×512 ×2 and 480×640, 2.2 MB raw. With `encoding="raw"` they travel as base64 strings inside a 2.9 MB JSON body. Measured per call (p50) with the sample payload, client in the repo `.venv` (Python 3.14), server pieces in `lerobot-cuda` (3.12) (`profile_json_path.py`, `profile_before.json`):

| Step | Where | ms |
| --- | --- | ---: |
| base64-encode 3 frames (`encode_image(..., "raw")`) | client | 4.7 |
| `json.dumps` of the 2.9 MB body | client | 3.5 |
| `json.loads` | server | 1.9 |
| base64-decode + shape checks + HWC→CHW (`validate_predict_payload`) | server | 3.3 |
| response `tolist` + `json.dumps` + client `json.loads` (7.5 kB) | both | 0.1 |
| socket transfer + HTTP parsing (remainder) | both | ≈1.6 |
| **Round trip against a null-model server** (`null_server.py`) | | **15.1** (14.7 on a re-run) |

So about 13 of the 15 ms are base64 and JSON over the image bytes. The response side does not matter.

## Change

`src/digital_twin_armigo/vla/wire.py` (numpy only) defines a binary message:
`b"AVF1" | u32 header length | JSON header | pad | raw array blobs (64 B aligned)`.
The header holds the ordinary JSON fields plus, for each array, its dtype, shape, offset and size.

- **Server** (`VLAPolicyServer`, so the sort server and every other user of it): a `/predict` with `Content-Type: application/x-armigo-arrays` is read straight into a bytearray. It is unpacked into zero-copy array views and then passed to the **same** `predictor.predict(payload)` as JSON. `decode_image` accepts arrays, and `validate_predict_payload` (shape checks, forbidden-camera and planner-leak guards, v3 contract) runs unchanged. The reply comes back in kind: `actions`, `end_step_probs` and `pooled_prefix` are float64 blobs. Errors stay JSON. JSON requests are untouched, so old clients keep working.
- **Client, opt-in:** `RemoteChunkPredictor(url, transport="binary")`, or `make_sort_remote_predictor(url, transport="binary")`. With `transport=None` (the default) the sort helper reads `ARMIGO_VLA_TRANSPORT`, so `sort_eval.py` and the other sort scripts can opt in without code changes: `ARMIGO_VLA_TRANSPORT=binary`. The default stays `json`. The binary client returns the same dict as JSON, with lists of floats.
- **Unpacking is defensive:** magic and header-length checks; only plain little-endian numeric dtypes (no object/pickle); every array must lie inside the body with a consistent shape and size; no key may be both a field and an array.
- The request handler now sets `TCP_NODELAY` (`disable_nagle_algorithm`), because a reply is written as a header write plus a body write.

Shared memory was not built. Once binary was in, the null-model round trip was 1.8 ms. About 1.2 ms of that is packing (one 2.2 MB join), unpacking, the HWC→CHW copy and the reply. The rest is loopback socket time, so shared memory could save under 1 ms (`breakdown_binary.jsonl`).

## Results

### Null-model server (transport only)

| Transport | Round trip p50 |
| --- | ---: |
| JSON (raw base64) | 14.7 ms |
| **binary** | **1.8 ms** |

### Real SmolVLA sort server, batch 1, single client

Run with `e2e_http_transport.py`, the same checkpoint and payload as `e2e_http.py`. Each server mode serves both transports from one client process. The transports alternate call by call, with 10 warm-up and N measured calls per transport, each with its own `noise_seed`.

N = 100 measured calls per transport and mode (`e2e_http_transport.json`).

| Server | Transport | Round trip p50 | p90 | Model (server-side) p50 | Overhead p50 | Overhead p90 | Overhead share of round trip |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| eager | JSON | 195.2 ms | 221.0 | 180.9 | 14.0 | 16.5 | 7 % |
| eager | **binary** | **184.8** | 201.2 | 183.0 | **1.9** | 2.5 | 1 % |
| `--cuda-graph` | JSON | 47.7 | 52.7 | 33.4 | 13.8 | 16.9 | 29 % |
| `--cuda-graph` | **binary** | **35.2** | 39.2 | 33.4 | **1.7** | 2.2 | 5 % |
| `--cuda-graph --compile=default` | JSON | 34.1 | 36.6 | 19.3 | 14.1 | 15.7 | 42 % |
| `--cuda-graph --compile=default` | **binary** | **21.3** | 23.2 | 19.1 | **1.7** | 2.3 | 8 % |

The binary transport cuts the per-call overhead from 13.8–14.1 ms to 1.7–1.9 ms in every mode, a saving of 12.1–12.3 ms. The JSON numbers repeat the earlier `e2e_http.py` run (14.2–14.4 ms), so the server's new `TCP_NODELAY` did not change the JSON path.

Batch-1 round trip with graph + compile: **34.1 → 21.3 ms**, about two-thirds of a 30 fps tick. With graph only: 47.7 → 35.2 ms.

## Equivalence

- **Real model:** In each of the three server modes, all 110 calls (10 warm-up + 100 measured) gave bitwise-identical `actions` and `end_step_probs` on the JSON and binary transports. That is 330/330, with 0 mismatches. Each call had a fresh `noise_seed`, and the two transports alternated order.
- **Unit tests** (`tests/vla/test_vla_wire.py`, 21 tests, no GPU):
  - The codec round trip keeps dtype, shape and bits (−0.0, subnormals, big-endian input, 0-d, empty, non-contiguous).
  - The response round trip equals the JSON text round trip bit for bit.
  - Malformed messages are rejected.
  - Over real HTTP, the JSON and binary clients feed the predictor byte-identical images, state, `noise_seed`, `zero_flow_noise`, `noise_latent` and `return_features`, and get identical replies. This holds for the generic `RemoteChunkPredictor` and for `make_sort_remote_predictor`.
  - Validation errors (shape, forbidden camera) reach the binary client as HTTP 400. A malformed binary body is rejected before the predictor runs.
  - The env var opt-in works.
- `test_p0_sort_server_binary_equals_json_bitwise` (opt-in, `ARMIGO_GPU_TESTS=1`): the real P0 server with `--cuda-graph`, 4 payloads covering seed, features, zero noise and `noise_latent`. Passes (22 passed together with the unit tests).
- Existing suites pass unchanged: `test_vla_s10_client`, `test_vla_sort_batched_server`, `test_vla_sort_carry`, `test_vla_grasp_prior_closed_loop`, `test_wp5_student_export`, `test_vla_grpo_client`, `test_vla_grpo_e2e` (31 passed, 6 skipped), and the CI fast set (98 passed). `ruff check` and `ruff format --check` over `src tests` are clean.

## Use

```
# opt in for any sort script that goes through make_sort_remote_predictor
$env:ARMIGO_VLA_TRANSPORT = "binary"
```

Recommendation: set `ARMIGO_VLA_TRANSPORT=binary` for latency-sensitive and large runs (real robot, closed-loop evals). It saves about 12 ms per call and leaves the numbers unchanged: the same validation path and bitwise-identical replies. The default stays JSON, because the change is opt-in, and old servers without the binary handler would answer a binary request with HTTP 400 "invalid JSON". Making binary the default for sort runs is a separate decision. Remaining overhead is about 1.7 ms, mostly the 2.2 MB frame copies and loopback transfer. Shared memory could save under 1 ms of that, so it is not worth it for now.
