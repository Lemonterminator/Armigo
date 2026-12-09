# SmolVLA sort policy latency on the RTX 5090: L1 + L2 results, 2026-12-09

Plan: [VLA_INFERENCE_LATENCY_PLAN_2026-12-09.md](VLA_INFERENCE_LATENCY_PLAN_2026-12-09.md). Scope: SmolVLA only (Linan, 2026-12-09: "只做SmolVLA，开始L1阶段，如果收益高自动继续L2").
Data: `F:/armigo/scratch/latency-5090-2026-12-09/{l1,l2}`. Branch `claude/smolvla-cuda-graph`.

## Setup

- **Checkpoint.** P1 weights (`bc_v3/bc_base_train512_10k/last`), bf16 as served (VLM weights in bf16, autocast).
- **Environment.** torch 2.11+cu130 in `E:/il/lerobot-cuda`. The `torch.compile` arms run in `E:/il/lerobot-cuda-triton`: an overlay venv that adds `triton-windows` 3.7.1 through a `.pth` pointing at the lerobot-cuda site-packages. The original env is unchanged.
- **Inputs.** 200 real observations from 100 train512 episodes (3 cameras, v3 state with zero bowl, both tasks), each with its own seeded flow-noise draw (`l1/inputs200.npz`, built by `bench_smolvla_latency.py make-inputs`).
- **What is timed.** Host uint8 frames to host actions, the server's predict path without HTTP. Batch 1 covers all 200 inputs. Batch 8 is 25 batches. The machine was idle.

## L1: overhead removal

| Variant | b1 p50 | b1 p99 | GPU kernel time | kernels / call | b8 p50 | vs eager bf16 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| eager bf16 (served today) | 184.7 ms | 190.7 | 33.8 ms | 15 685 | 248.6 ms | reference |
| eager fp32 | 191.4 | 195.3 | 49.8 | 14 541 | – | mean \|Δa\| 1.53 mrad, max 21.7 mrad |
| **CUDA graph** | **34.3** | 35.4 | 33.1 | 15 554 | **95.6** | **bitwise equal** (actions, end probs, pooled features) |
| CUDA graph + bf16 Linear pre-cast | 33.5 | 34.4 | 31.8 | 14 992 | 94.6 | bitwise equal |
| CUDA graph + SDPA attention | 37.0 | 38.0 | 36.2 | 16 786 | 95.4 | mean 1.20 mrad. Slower, dropped |
| CUDA graph + `torch.compile` default | 19.7 | 20.4 | 19.1 | 4 566 | 64.2 | mean 1.50 mrad, max 22.8 mrad. 46 s compile at start-up |
| CUDA graph + `torch.compile` max-autotune | 17.0 | 17.2 | 16.5 | 4 128 | 57.2 | mean 1.55 mrad, max 28.0 mrad. 184 s compile |

Findings:

1. **The CUDA graph alone is 5.4× faster at batch 1 and 2.6× at batch 8, with bitwise-identical outputs on 200 real inputs.** Latency now equals GPU kernel time, so launch overhead is gone.
   - Capture needed four data-independent pieces made static. Each is evaluated eagerly once and then reused:
     - SigLIP position ids (`bucketize` plus a boolean scatter, which is a host sync)
     - the SigLIP patch / attention mask
     - LeRobot's per-call `torch.tensor(list)` constants
     - the image special-token ids
   - The tokens and noise are copied into static buffers.
2. **`torch.compile` (Inductor fusion) halves the GPU time again** (33 → 16.5–19 ms; kernels 15.6k → 4.1–4.6k). It is not bitwise. Its distance from eager bf16 (mean 1.5 mrad) equals the distance between eager bf16 and eager fp32, and compile vs fp32 equals bf16 vs fp32. So it is a different bf16 rounding of the same function, not a new error source. It still has to pass the closed-loop gate (Tier B).
3. **SDPA did not help.** The additive float mask needed for bit-safe masking routes to the mem-efficient kernel, and the extra mask kernels outweigh the saving.
4. The End-Step Head reads only the prefix, so its argmax disagreements in the compile/fp32 rows (90–93 % agreement) come from prefix rounding. The probabilities are often flat across neighbouring classes.

## L2: fewer flow steps (open loop, CUDA graph)

| Steps | b1 p50 | b8 p50 | mean \|Δa\| vs 10 steps | max \|Δa\| | first-action max \|Δa\| | end argmax agree |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 34.3 ms | 95.6 ms | 0 | 0 | 0 | 1.00 |
| 5 | 23.5 | 77.3 | 3.6 mrad | 32.5 mrad | 15.8 mrad | 1.00 |
| 3 | 19.3 | 70.2 | 8.0 | 73.1 | 35.2 | 1.00 |
| 2 | 17.0 | 66.9 | 13.0 | 99.0 | 60.4 | 1.00 |

The prefix costs about 13 ms and each Euler step about 2.1 ms. Five steps already deviate 2.4× more than the bf16-vs-fp32 noise.

## L2: closed loop (dev400c salt 0, batched pad-to-max ×12, EMA 0.35, stop-commit K = 15)

References are eager-server runs: P1 331/400 (`overnight_2026-12-03/dev400c/commit15_salt0`, wall 1 610 s) and P1 + DSRL det 371/400 (`dsrl/eval_dev400c/det`).

All arms ran on the CUDA-graph server. `identical` counts layouts whose (outcome, ready frame, inference calls) match on both branches.

| Arm | Policy | Server | Dual / 400 | vs reference: gained / lost, McNemar p | identical | eval wall |
| --- | --- | --- | ---: | --- | ---: | ---: |
| A0 | P1 | graph, 10 steps | **331** | vs P1 eager 331: 0 / 0, p = 1 | **400** | 1 131 s (eager 1 610) |
| S5 | P1 | graph, **5 steps** | 311 | vs P1 eager: 14 / 34, **p = 0.0055** | 7 | 1 137 s |
| C10 | P1 | graph + compile default, 10 steps | 332 | vs A0: 13 / 12, p = 1 | 28 | 1 279 s ¹ |
| D10 | P1 + DSRL det | graph, 10 steps | **372** | vs DSRL eager (12-06) 371: 3 / 2, p = 1 | 19 ² | 1 121 s (eager 1 671) |
| DC10 | P1 + DSRL det | graph + compile default, 10 steps | **372** | vs D10: 3 / 3, p = 1 | 18 | **754 s** |

S3 and DSRL with 5 steps were cancelled once S5 failed.

¹ C10 shared the machine with a 24-layout eager diagnostic run, so its wall time is inflated.
² Not a graph effect. The 12-06 DSRL reference predates the DSRL commit fe98e68 (run at 07:09, commit at 07:42). On 24 layouts, today's eager server and the graph server agree on 24/24, and both agree with the 12-06 run on 0/24 (`l2/check_eager_dsrl24`). Success is unchanged (372 vs 371). The CUDA graph is bitwise in the DSRL path too: `noise_latent` plus the returned pooled features.

**Gates.**
- **CUDA graph: Tier A, closed-loop identical.** 400/400 identical P1 outcomes.
- **torch.compile: Tier B passed.** Pooled over P1 and DSRL (800 pairs), 16 gained vs 15 lost: Δ = +0.1 pp, 95 % CI about [−1.2, +1.5] pp, inside the −2 pp margin.
- **Fewer flow steps: failed.** 5 steps loses 5 pp (p = 0.0055). The noise→action map of 10 Euler steps is part of the policy, and the BC- and DSRL-tuned behaviour depends on it. Fewer steps would need distillation (L4).

## End-to-end, single client through the HTTP server (batch 1, `e2e_http.py`)

| Server | Round trip p50 | Model (server-side) p50 | HTTP + JSON overhead |
| --- | ---: | ---: | ---: |
| eager | 195.6 ms | 181.4 ms | 14.2 ms |
| `--cuda-graph` | 48.0 | 33.7 | 14.3 |
| `--cuda-graph --compile=default` | **33.6** | 19.2 | 14.4 |

The HTTP / JSON image transport now costs 30–43 % of end-to-end latency. Addressed by the opt-in binary transport: overhead 14 → 1.7 ms, bitwise-identical replies ([SMOLVLA_TRANSPORT_RESULT_2026-12-09.md](SMOLVLA_TRANSPORT_RESULT_2026-12-09.md)).

## Recommendation

1. **Serve SmolVLA with `--cuda-graph` by default.** It has no numeric change and needs no new dependency. Batch-1 model latency drops from 185 to 34 ms, and eval wall time by about 30 %. Compare arms only within one server mode as before; graph and eager are interchangeable here, being bitwise equal.
2. **Use `--cuda-graph --compile=default` where latency matters** (real robot, large evals). It passed the closed-loop gate, takes 19 ms model time and 34 ms end to end (one 30 fps tick), and cut DSRL eval wall time from 1 671 to 754 s.
   - Cost: it needs the Triton overlay env (`--server-python E:/il/lerobot-cuda-triton/Scripts/python.exe`) and about 30–50 s of compile at server start (`--server-startup-timeout`).
   - max-autotune adds 2.7 ms of saving for 184 s of compile, which is not worth it for servers that restart per eval.
3. **Do not reduce flow steps** without step distillation.
4. **Open items.**
   - L1g: done, binary frame transport (`ARMIGO_VLA_TRANSPORT=binary`), saves about 12 ms per call; see the transport result note.
   - Retire the 12-06 DSRL det reference in favour of D10 (372).
   - L3 (FP8 / TensorRT) only if a target below 20 ms is needed. After compile, the GPU time is about 16–19 ms.

## Reproduce

```
# latency + parity (lerobot env; compile arms need the triton overlay env)
E:/il/lerobot-cuda/Scripts/python.exe scripts/vla/bench_smolvla_latency.py run --name graph_bf16 --cuda-graph --inputs F:/armigo/scratch/latency-5090-2026-12-09/l1/inputs200.npz --out <out>.json --batch8 --ref F:/armigo/scratch/latency-5090-2026-12-09/l1/eager_bf16.json
# closed loop
bash F:/armigo/scratch/latency-5090-2026-12-09/l2/run_arm.sh <name> <num_steps> <dsrl 0|1> [--server-python ... --server-startup-timeout 900 --server-arg=--compile=default]
python F:/armigo/scratch/latency-5090-2026-12-09/l2/compare_arms.py <reference_dir> <arm_dir> ...
```

Tests: `tests/vla/test_smolvla_cuda_graph.py` (tiny-model bitwise checks across replays and batch sizes, the noise=None path and shape guard; P0 server bitwise check with `ARMIGO_GPU_TESTS=1`). It and `test_vla_sort_batched_server.py` pass: 8 passed.
