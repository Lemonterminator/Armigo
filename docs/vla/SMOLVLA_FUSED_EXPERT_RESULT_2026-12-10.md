# SmolVLA sort policy: layer-fused Triton flow expert (scheme A), 2026-12-10

Follows the stage split: in-graph timing events showed that the 10 flow-expert steps dominate batch-1 time. Per step the expert ran 267 small kernels (about 115 cuBLAS GEMMs at M = 50 plus Inductor pointwise kernels), bound by per-kernel latency. Scheme A replaces the expert's denoise forward with **5 Triton kernels per layer**:

| Kernel | Fuses |
| --- | --- |
| RMSNorm prologue + Q/K/V GEMM + RoPE epilogue | input_layernorm, q/k/v_proj, apply_rope (cross-attention layers: Q only) |
| attention | GQA over cached prefix keys + suffix keys, boolean mask, two-pass fp32 softmax |
| o_proj + residual | o_proj, `+= hidden_states` |
| RMSNorm prologue + gate/up GEMM + SiLU·up epilogue | post_attention_layernorm, gate/up_proj, act, mul |
| down + residual | down_proj, `+= residual` (split-K with last-arriver epilogue) |

- The cross layers' expert K/V projection of the cached VLM keys/values, and the RoPE tables, run once per prefix, like `--hoist-kv`.
- The prefix (vision, VLM, End-Step Head) is untouched.
- The kernels keep LeRobot's rounding points under bf16 autocast:
  - bf16 GEMM outputs
  - fp32 RoPE
  - bf16-rounded attention scores
  - fp32 softmax
  - bf16 probabilities

  Only the accumulation order differs.

Code: `src/digital_twin_armigo/vla/smolvla_fused_expert.py`, flag `--fused-expert` in `sort_policy_server.py` and `bench_smolvla_latency.py`. The flag needs Triton (env `E:/il/lerobot-cuda-triton`) and does not combine with `--hoist-kv` / `--fuse-proj`. Tests: `tests/vla/test_smolvla_fused_expert.py`. Data and scripts: `F:/armigo/scratch/fused-expert-2026-12-10`.

## Expert stack alone (16 layers, one denoise forward, batch 1, inside a CUDA graph)

| Variant | Time |
| --- | ---: |
| LeRobot eager ops in a graph | 2.67 ms |
| fused, first configs | 0.95 ms |
| fused, tuned configs (`sweep.py`, coordinate descent; split-K for down / o, query block 16 for attention) | **0.58 ms** |

Kernel time per forward after tuning, total 560 µs:

| Kernel | Time |
| --- | ---: |
| gate/up | 157 µs |
| attention | 135 µs |
| Q/K/V | 117 µs |
| down | 89 µs |
| o | 62 µs |

The DRAM floor for the ~193 MB of expert weights per step is about 110 µs.

## Batch-1 end to end (`ab_fused.py`, interleaved in one process, 200 real inputs, 2 rounds, two repeats)

| Server variant | p50 | action vs eager bf16: mean / max | End-head argmax vs eager |
| --- | ---: | --- | ---: |
| `--cuda-graph` | 34.3 ms | bitwise | 1.000 |
| `--cuda-graph --fused-expert` | **19.4 ms** | 0.60 / 8.5 mrad | **1.000 (probs bitwise)** |
| `--cuda-graph --compile=default --hoist-kv --fuse-proj` | 17.3–17.4 ms | 1.49 / 22.8 mrad | 0.915 |
| `--cuda-graph --compile=default --fused-expert` | 17.0–17.5 ms | 1.32 / 18.8 mrad | 0.935 |
| `--cuda-graph --compile=max-autotune-no-cudagraphs --fused-expert` | 16.8–17.1 ms | 1.35 / 16.8–24.3 mrad | 0.91–0.94 |

Other Claude sessions shared the GPU intermittently during this work. Runs taken under that load (base 60–80 ms) were discarded. The table is from runs with the GPU idle before and after.

## Reading

- **Without compile, the fused expert matches compile's speed with tighter numerics.**
  - 34.3 → 19.4 ms, which is about what compile default gives (19.7 ms on 12-09).
  - The prefix stays eager: End-head probabilities are bitwise and the action deviation is 0.60 mrad, against 1.5 mrad for compile.
  - No Inductor compile at server start (1 s instead of 20–100 s).
- **With compile, it adds almost nothing over `--hoist-kv --fuse-proj`.** The Inductor-compiled expert step is already about 0.6 ms, the same as the fused stack. Compile's remaining gain is in the prefix: vision 9.1 → 7.6 ms, VLM 2.6 → 1.3 ms.
- **Headroom:** the fused stack is at 0.58 ms per step against a ~0.11 ms bandwidth floor and ~0.2 ms of launch floor (80 kernels). Closer-to-roofline GEMMs and attention are worth perhaps another 0.2–0.25 ms per step, about 2 ms per inference.
- **Not yet done:** batch-8 config tuning; the configs were tuned for M = 50. Batch 8 is numerically checked: the same error as batch 1, and the stack takes 1.8 ms against 5.6 ms in eager graph.

## Closed loop (dev400c salt 0, batched pad-to-max ×8, EMA 0.35, stop-commit K = 15; settings of the L2 study)

| Arm | Policy | Server | Dual / 400 | vs reference | eval wall |
| --- | --- | --- | ---: | --- | ---: |
| FX10 | P1 | graph + fused | 328 | A0 (graph) 331: 12 / 15, p = 0.70 | 855 s (A0 1 131) |
| DFX10 | P1 + DSRL det | graph + fused | 372 | D10 (graph) 372: 2 / 2, p = 1 | 821 s (D10 1 121) |

**Tier B, pooled over 800 pairs: 14 gained / 17 lost, Δ = −0.38 pp, 95 % CI [−1.74, +0.99] pp.** The gate passes the −2 pp margin.

- Data: `F:/armigo/scratch/fused-expert-2026-12-10/l2`.
- **Renderer caveat (found after the run):** the eval-defaults session found that MuJoCo rendering flipped from the AMD iGPU to the RTX 5090 around 07:30 UTC on 12-10, with no env change; see `F:/armigo/scratch/eval-defaults-2026-12-10/RESULT.md` §5.
  - FX10 / DFX10 ran from 07:38 UTC, so they very likely rendered on the 5090. The A0 / D10 references (12-09) very likely rendered on the iGPU. The eval outputs do not record the renderer.
  - The pairs above therefore mix two changes: the fused expert and the renderer. The combined change is still non-inferior, but the gate is **not a clean test of `--fused-expert` alone**.
  - The eval wall drop (1 131 → 855 s) is also partly the renderer: 48 layouts take 136–154 s on the 5090 against 175 s on the iGPU.
  - Clean follow-up: rerun a graph (non-fused) baseline for P1 and P1 + DSRL on the same renderer as FX10 / DFX10, once the eval renderer contract is fixed.

### Re-pairing against 5090-rendered graph baselines (12-11)

The eval-defaults session ran these baselines with every layout verified as 5090-rendered (`F:/armigo/scratch/baseline-5090-2026-12-10`). The FX10 / DFX10 renderer is still unverified.

| Pair | Reference | Fused | gained / lost | McNemar p |
| --- | ---: | ---: | --- | ---: |
| P1_r1 → FX10 | 333 | 328 | 14 / 19 | 0.49 |
| P1_r2 → FX10 | 339 | 328 | 9 / 20 | 0.061 |
| DSRL_det → DFX10 | 373 | 372 | 3 / 4 | 1.0 |
| *Noise floor: P1_r1 → P1_r2 (same config)* | *333* | *339* | *15 / 9* | *0.31* |

- Pooled with DSRL:
  - against r1: 17 / 23, Δ −0.75 pp, CI about [−2.3, +0.8]
  - against r2: 12 / 24, Δ −1.5 pp, CI about [−3.0, −0.0]
  - **Neither pairing clears the −2 pp gate cleanly.**
- **The P1 noise floor is as large as the fused effect.** Two identical graph runs on the 5090 differ by 6 successes and agree on only 36 / 400 layouts. One fused run cannot separate a ~1–2 pp effect from render noise.
- **Wall time is not comparable.** FX10 / DFX10 ran with no calibration cache (855 / 821 s). The baselines ran with the cache: 717 s cold, about 550 s warm. The earlier "1131 → 855 s" gain is withdrawn.
- **Verdict under the round's acceptance standard (12-11, see `SMOLVLA_LATENCY_ACCEPTANCE_2026-12-11.md`): ACCEPTED.**
  - The gate is the deployed configuration, P1 + DSRL det: DFX10 372 vs 373, 3 / 4, CI lower bound within −2 pp.
  - P1 alone is recorded, not gated: 328 vs 333 / 339, about −1 to −3 pp. One 400-layout run cannot resolve this, since P1 against itself already reaches a CI lower bound of −4 pp.
  - Ship it as an opt-in flag. Its combination with the S5 distilled student is gated separately.
- About 2.5 minutes at the start of FX10 overlapped a 48-layout smoke eval from another session. That adds outcome flips in both directions; it does not bias the comparison.
