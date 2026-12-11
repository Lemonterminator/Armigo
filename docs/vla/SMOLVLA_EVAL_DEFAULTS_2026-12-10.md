# SmolVLA sort eval: defaults and renderer contract (2026-12-10)

Scope: `scripts/vla/sort_eval.py`, the batched closed-loop eval of the sort policy (P1 = bc_base_train512_10k, DSRL det).
Raw runs and the full log: `F:/armigo/scratch/eval-defaults-2026-12-10/RESULT.md`, baselines in `F:/armigo/scratch/baseline-5090-2026-12-10/`.

## New defaults

| flag | old | new |
| --- | --- | --- |
| `--server-mode` | `per-replica` | `batched` |
| `--pad-to-max` | off | on (max-batch 8) |
| `--replicas` (workers) | 4 | 12 |
| `--cuda-graph` | off | on (bitwise vs eager) |
| `--calib-cache` | off | `F:/scratch/calib_cache` (`""` = off; `ARMIGO_CALIB_CACHE` wins) |
| `--require-renderer` | – | `NVIDIA GeForce RTX 5090` (`""` = allow any) |
| `--allow-shared-gpu` | – | off: warn when another process holds the GPU |

Each layout row records `gl_renderer`; the summary lists `gl_renderers`.

## Evaluation contract

- MuJoCo renders on the RTX 5090. A worker that gets another GL renderer (the AMD iGPU) stops the eval.
  Cause of the flip: `.venv\Scripts\python.exe` launches `C:\Python314\python.exe`, which needs its own Windows GPU preference.
- Arms are compared only with controls rendered on the same renderer.
- On the 5090 two runs of the same config are not identical per layout (P1 r1 vs r2: 15 gained / 9 lost, McNemar p = 0.31, 36/400 identical).
  Use paired McNemar / CI. Per-layout "identical" gates are void.
- The hand-eye calibration cache is a cache, not a skip: its key includes layout, seed, config, rig source, hand-eye file and GL renderer, and cached results are bitwise equal to fresh ones.

## Findings

- Numerics: at a fixed batch shape (pad8) outputs are bitwise invariant to row position and filler rows. Across batch sizes they are not (mean 1.2–1.4 mrad). Keep pad8.
- Latency per batch (ms): graph b1 33 / b4 61 / b8 93; compile b1 19 / b4 46 / b8 64.
- Worker time: hand-eye calibration ~46 %, waiting for /predict ~26 %, policy-loop renders ~15 %. The bottleneck is calibration and rendering, not inference: 16 workers or `--compile` gave no wall gain without the cache (192 layouts: 583–607 s for all four).
- Calibration cache: run part −25 % cold, −49 % warm (48/48 identical, iGPU).
- GPU contention from other jobs breaks reproducibility and timings. Run evals in an exclusive GPU window.

## 5090 baselines (dev400c salt 0, EMA 0.35, K15, new defaults)

| arm | dual / 400 | wall s |
| --- | ---: | ---: |
| P1_r1 | 333 | 717 (cold cache) |
| P1_r2 | 339 | 549 |
| DSRL_det | 373 | 556 |

- No shift vs the old iGPU references (P1 331, DSRL 372).
- DSRL vs P1: 44 gained / 4 lost.
- Wall for 400 layouts: 1131 s → ~550 s (−51 %).
