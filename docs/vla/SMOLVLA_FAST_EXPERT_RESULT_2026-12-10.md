# SmolVLA sort policy: less redundant work in the flow-expert loop, 2026-12-10

Follows the PTQ study ([SMOLVLA_PTQ_RESULT_2026-12-10.md](SMOLVLA_PTQ_RESULT_2026-12-10.md)). That study found the batch-1 time is dominated by the action expert: about 1 120 small GEMMs per inference, bound by launch latency, not by compute. So the lever is fewer launches, not lower precision.
Code: `src/digital_twin_armigo/vla/smolvla_fast_expert.py`, server flags `--hoist-kv` and `--fuse-proj`, the same flags in `bench_smolvla_latency.py`. Tests: `tests/vla/test_smolvla_fast_expert.py`.
Data: `F:/armigo/scratch/fast-expert-2026-12-10` (`ab_graph.json`, `ab_compile.json`, `b8_check.json`, `e2e_fast_expert.json`, `l2/`).

## Changes

**`--hoist-kv`: bitwise equal.**
- In SmolVLA's `cross_attn` mode, 8 of the 16 expert layers attend to the cached VLM prefix.
- On every one of the 10 denoise steps, LeRobot's `forward_cross_attn_layer` re-projects the cached prefix keys and values through the expert's `k_proj` / `v_proj`, re-expands them for GQA, and upcasts the keys to fp32. All of that depends only on the prefix.
- The patch runs exactly those ops once, right after the prefix pass, and stores the results next to the KV-cache entry. The denoise steps reuse them.
- Same ops on the same inputs, so the outputs are bit for bit the same. Per inference this removes 792 kernels: 144 GEMMs (M = 241) and about 650 elementwise kernels.

**`--fuse-proj`: one wider GEMM instead of several.**
- The expert's self-attention layers project the same input through `q_proj`, `k_proj` and `v_proj`, and every expert MLP through `gate_proj` and `up_proj`. The patch concatenates those weights and runs one GEMM each: 32 fewer launches per step, 320 per inference.
- The function is the same, but cuBLAS may pick another kernel for the wider matrix.
- Measured on 200 real inputs: it is **bitwise equal at batch 2, 4, 8 and 12**. Only at batch 1 does it differ: mean |Δa| 0.60 mrad, max 7.3 mrad, end-step probabilities unchanged. That is below the 1.3–1.5 mrad floor of any bf16-sized perturbation.

Both patches leave the prefix (VLM, vision) untouched and work with `--cuda-graph` and `--compile`.

## Batch-1 latency

The GPU clock state drifts between runs on this machine; the plain graph measured 33.5 ms or 38–41 ms in different runs. So the variants were timed **interleaved in one process**, one model copy each, call by call on the same 200 inputs, 2 rounds (`ab_bench.py`). Δ is the median of paired per-input differences.

| Server | Variant | p50 | Δ vs base | Parity |
| --- | --- | ---: | ---: | --- |
| `--cuda-graph` | base | 38.2 ms ¹ | – | = eager bf16 |
| | `--hoist-kv` | 36.9 | **−1.34 ms** | **bitwise** |
| | `--hoist-kv --fuse-proj` | 35.6 | **−2.56 ms** | 0.60 mrad mean (batch 1 only) |
| `--cuda-graph --compile=default` | base | 18.65 | – | (compile: 1.50 mrad vs eager) |
| | `--hoist-kv` | 18.11 | −0.54 ms | bitwise vs compile base |
| | `--hoist-kv --fuse-proj` | **16.77** | **−1.88 ms (−10 %)** | 0.53 mrad vs compile base |

¹ The slow clock state during this run; the same graph measured 33.5–34.3 ms on other runs. The paired deltas are what carries over.

Compile already fuses the elementwise kernels, so the hoist saves less there. The fused GEMMs save more, because Inductor leaves the GEMMs as separate launches.

**End to end over HTTP, binary transport** (`e2e_fast_expert.py`, 100 calls per transport, same process and back to back):

| Server | Round trip p50 (binary) | Model p50 | JSON round trip p50 |
| --- | ---: | ---: | ---: |
| `--cuda-graph --compile=default` | 21.8 ms | 19.7 | 34.1 |
| + `--hoist-kv --fuse-proj` | **19.8 ms** | 17.9 | 32.2 |

Since yesterday (34 ms end to end with compile and JSON), batch-1 latency through the server is now 19.8 ms. That is 0.6 of a 30 fps tick.

## Closed loop (dev400c salt 0, batched pad-to-max ×8, EMA 0.35, stop-commit K = 15; same settings and references as the L2 study)

| Arm | Policy | Server | Dual / 400 | vs reference | identical |
| --- | --- | --- | ---: | --- | ---: |
| F10 | P1 | graph + hoist + fuse | 331 | A0 (graph) 331: 0 / 0 | **400** |
| DF10 | P1 + DSRL det | graph + hoist + fuse | 372 | D10 (graph) 372: 0 / 0 | **400** |
| CF10 | P1 | graph + compile + hoist + fuse | 327 | A0 331: 15 / 19, p = 0.61. C10 (compile) 332: 15 / 20, p = 0.50 | 28 / 24 |
| DCF10 | P1 + DSRL det | graph + compile + hoist + fuse | 373 | D10 372: 2 / 1, p = 1. DC10 (compile) 372: 2 / 1 | 14 / 30 |

- **Graph arms: identical outcomes, 800/800**, as expected from the open-loop check. The eval server pads to batch 8, where both patches are bitwise.
- **Compile arms, Tier B:**

  | Comparison (P1 + DSRL, 800 pairs) | gained / lost | Δ | 95 % CI |
  | --- | --- | ---: | --- |
  | against the graph references (as compile was gated on 12-09) | 17 / 20 | −0.38 pp | **[−1.87, +1.12] pp** |
  | against the compile references | 17 / 21 | −0.50 pp | [−2.01, +1.01] pp |
  | compile alone on 12-09, for comparison | 16 / 15 | +0.12 pp | [−1.24, +1.49] pp |

  The first comparison passes the −2 pp margin. The interval is wider than compile's own because more layouts flipped (37 against 31), but both intervals include 0. A changed Inductor graph re-rolls the bf16 rounding of every fused kernel, so the compiled arms are not identical to each other in any case.

## Recommendation

1. **Turn on `--hoist-kv` everywhere.** It is bitwise equal and saves 1.3 ms (graph) or 0.5 ms (compile) at batch 1. It is a candidate for becoming the default.
2. **`--fuse-proj`:**
   - It is bitwise for every batched / padded server (batch ≥ 2), so it is free there, though it saves little: batch-8 GEMMs are not launch-bound.
   - With graph only at batch 1 it is not bitwise (0.6 mrad mean, under the bf16 floor) and saves another 1.2 ms. No closed-loop gate was run for that exact setting, because the eval servers pad to batch 8.
   - **Use it with compile for batch-1 latency (real robot):** model 18.65 → 16.77 ms, end to end 19.8 ms with the binary transport. It passed the compile-style Tier B gate.
3. **Next lever for batch 1:**
   - Of the ~17 ms compiled model time, the expert loop is still the largest part. Its fp32 attention matmuls (LeRobot upcasts Q and K) and the remaining ~670 small GEMMs are what is left.
   - Batching the 10 Euler steps is impossible, since they are sequential. The options are a fused attention kernel (not bitwise; SDPA was slower on 12-09) or TensorRT (L3c).
