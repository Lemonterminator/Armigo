# ACT / SmolVLA inference latency on the RTX 5090: experiment plan, 2026-12-09

Goal: cut batch-1 policy latency on this machine (RTX 5090, torch 2.11+cu130, Windows, env `E:/il/lerobot-cuda`)
without losing closed-loop success. The Intel edge laptop is out of scope for now; §7 notes what carries over.

Probe scripts and raw JSON: `F:/armigo/scratch/latency-5090-2026-12-09/`.

## 1. Models in scope

| Model | Checkpoint | Size | Inputs | Output |
| --- | --- | --- | --- | --- |
| ACT (grasp) | `F:/scratch/grpo/r1/iter-0060` (recommended G0 checkpoint, 383/400) | ResNet18 ×3 cams, 4 enc / 1 dec layers, d 512 | top_rgb 416×512, top_depth 416×512, wrist 480×640, state 38, grasp prior 6 | chunk 100 × 6 |
| SmolVLA (sort) | `F:/scratch/smolvla-sort-2026-12-02/bc_v3/bc_base_train512_10k/last` (P1 weights; P1 = + EMA 0.35 / commit 15; best policy = P1 + DSRL det actor) | 451 M, 16 VLM layers, expert width 0.75, images padded to 512 | same 3 cams + task text | chunk 50 × 6, 10 Euler flow steps |

The control loop runs at 30 fps, so one tick is 33 ms.

## 2. Baseline measured today (batch 1, idle GPU, eager)

`latency_probe.py`: 50 calls (ACT) or 30 calls (SmolVLA) after warm-up. Images are already on the GPU. GPU kernel time is the sum of CUDA kernel durations from torch.profiler for one call.

| Model | Precision | Wall p50 | GPU kernel time | CUDA kernels / call | Wall p50, batch 8 |
| --- | --- | ---: | ---: | ---: | ---: |
| ACT | bf16 | 12.96 ms | 3.43 ms | 1 244 | 17.31 ms |
| ACT | fp32 | 12.18 ms | 4.48 ms | 1 050 | 21.71 ms |
| SmolVLA | bf16 | 203.5 ms | 33.55 ms | 15 674 | 241.1 ms |
| SmolVLA | fp32 | 209.7 ms | 49.28 ms | 14 530 | 328.3 ms |

The SmolVLA bf16 time splits as prefix (vision + language + state, KV fill) 28.7 ms and the 10 denoise steps 150.9 ms. The rest is preparation and the end head.

The closed-loop client adds about 10 ms of HTTP overhead and 1.3 ms of image encoding per camera (`profiling/client_breakdown.json`, 2026-12-03).

**Diagnosis: both models are launch-bound.** The GPU is busy for only 16 % of SmolVLA's wall time and 26 % of ACT's. The rest is Python and kernel-launch overhead of about 11 µs per kernel. The evidence for this:
- Batch 8 costs almost the same as batch 1.
- bf16 is no faster than fp32 at batch 1.
- Eager PyTorch on the 5090 is slower than OpenVINO on the Intel Arc B390 iGPU (86–150 ms for SmolVLA). OpenVINO compiles a static graph.

This also means latency depends on CPU load. Co-scheduled MuJoCo workers slow inference down even when the GPU is free.

## 3. Feasibility probe done today: CUDA Graph on the SmolVLA denoise loop

`denoise_graph_probe.py` captured `denoise_step` with a fixed prefix KV cache. It needed one fix: `embed_suffix` builds its attention-mask tensor from a Python list on every call, and that tensor is now cached on the device.

| 10-step denoise | p50 | max \|Δ\| vs eager |
| --- | ---: | ---: |
| eager | 150.9 ms | — |
| one graph per step, replayed 10× | 21.7 ms | **0.0** (bitwise) |
| the whole 10-step loop in one graph | 21.7 ms | **0.0** |

That is 7× faster with identical numerics.

Full capture of `predict_chunk` still fails: SmolVLM's vision tower moves a CPU `patch_attention_mask` to the GPU, and ACT builds its latent with `torch.zeros(...).to(device)`. Both are fixable in a wrapper.

Projection: SmolVLA goes from about 203 ms to about 35–50 ms, and ACT from about 13 ms to about 4 ms, with no change to the numbers they compute.

## 4. Measurement protocol (used for every arm)

- **Harness.** Extend `profiling/server_microbench.py` into `scripts/vla/bench_latency.py --model {act,smolvla} --variant <name>`. It records p50 / p90 / p99 over 200 calls, the GPU kernel time, the kernel count and peak memory, at batch 1 and batch 8 (batch 8 matches the batched eval server with `--pad-to-max 8`).
- **Inputs.** 200 real recorded payloads per model, not random tensors. The Intel profile showed that random inputs can hide image-path bugs.
- **Two load conditions.** (a) Idle machine. (b) 12 MuJoCo workers running, the eval configuration. Launch-bound code is sensitive to CPU load, so (b) is the number that matters for eval wall time.
- **End to end.** Also time client to server to action on 8 layouts (`client_breakdown.py`), so that HTTP and encoding are visible once the model is fast.
- **Numeric fidelity.**
  - Tier A, should be numerics-preserving: max |Δaction| ≤ 1e-5 rad against eager on the 200 payloads, with fixed noise for SmolVLA. Bitwise equal is preferred. No closed-loop rerun is needed if Tier A holds.
  - Tier B, numerics change: open-loop MAE and max |Δ| on 1 000 payloads, plus paired closed-loop non-inferiority.
    - ACT: 200-seed G0 (5100001–200, fp32 reference 192/200).
    - SmolVLA: dev400c salt 0, P1 + DSRL det (371 reference), batched pad-to-max mode, McNemar on discordant pairs. Margin −2 pp.
    - Pin RGB for paired prefixes ([[act-run-nondeterminism-cause]]).

## 5. Experiments, in priority order

### L1: remove the overhead (Tier A, no retraining). Expected to be the largest gain.

| ID | Change | Expected | Gate |
| --- | --- | --- | --- |
| L1a | CUDA-graph the 10-step denoise loop inside `SmolVLAWithEndHead.predict_chunk`, recapturing per batch size. The prefix KV is copied into static buffers. | denoise 151 → 22 ms | bitwise |
| L1b | Make the prefix capturable: precompute the SigLIP `patch_attention_mask` and position ids for the fixed 512 grid (the same constant folding the Intel team did for `Bucketize`), and cache the language tokens on the device. | prefix 29 → ~8–10 ms | bitwise |
| L1c | One graph for the whole `predict_chunk`: GPU-side resize-pad and normalize, pinned host staging buffers, `non_blocking` copies, end head inside. | SmolVLA total ~33–40 ms (its GPU time is 33.5 ms) | bitwise |
| L1d | Same for ACT: a pinned or device-side zero latent, then capture `policy.model` + end head. | ACT 13 → ~4 ms | bitwise |
| L1e | Replace SmolVLA's `eager_attention_forward` (matmul, fp32 softmax) with `F.scaled_dot_product_attention` (flash or mem-efficient kernel). | lower GPU time, fewer kernels | Tier A at 1e-5, else Tier B |
| L1f | `torch.compile` (inductor, `max-autotune`, CUDA graphs). It needs Triton, which this env lacks: install `triton-windows` into a **copy** of the env. Kernel fusion lowers GPU time beyond what graphs alone do. Compare with L1c. | GPU time −20–40 % | Tier A or B (fusion can reorder fp ops) |
| L1g | Server path: drop the HTTP and PNG/npy round trip. Use shared-memory uint8 frames or an in-process predictor for local eval. | −10 ms end to end | — |

L1 exit criterion: SmolVLA end-to-end batch-1 latency ≤ 50 ms and ACT ≤ 6 ms, with Tier A passed.

### L2: reduce the compute without retraining (Tier B, needs the closed-loop gate)

| ID | Change | Note |
| --- | --- | --- |
| L2a | bf16 vs fp16 autocast, and TF32 for the fp32 path | ACT GRPO numbers were produced in fp32. Check the ACT bf16 drift again ([[act-run-nondeterminism-cause]]). |
| L2b | Flow steps 10 → 5 → 3 | Saves about 2 ms of GPU time per step after L1. **The DSRL actor was trained on the 10-step noise→action map.** Changing the steps invalidates that map, so P1 alone and P1 + DSRL must be re-evaluated separately. Retraining the DSRL actor would be a separate decision. |
| L2c | Fewer vision tokens: only pad the 416×512 cameras to 512 if accuracy holds, or crop | Changes inputs. Probably goes to L4 (retrain). |

### L3: quantization (do it after L1, when GPU time actually dominates)

The 5090 is Blackwell (sm_120), with FP8 and NVFP4 tensor cores. At batch 1 the matmuls are small: M ≈ 240 prefix tokens and 50 suffix tokens. Weight-only INT4 helps little here, and FP8 W8A8 is the realistic choice. It only pays once L1 has removed the 80 % overhead.

| ID | Change | Expected |
| --- | --- | --- |
| L3a | torchao FP8 (dynamic per-row W8A8) on the VLM text layers and the action expert; SigLIP kept in bf16 first | GPU time −20–35 % on those blocks |
| L3b | FP8 SigLIP vision encoder | 74 % of SmolVLA FLOPs per observation, per the Intel static profile; check vision-output cosine on real frames |
| L3c | TensorRT path: an ONNX export split into (vision + prefix KV) and (one denoise step), FP16 then FP8 via ModelOpt, TRT + CUDA graph. The same ONNX feeds OpenVINO on the Intel laptop. | highest ceiling, about 10–20 ms total, highest effort |
| L3d | ACT: TensorRT FP16, and INT8 for ResNet18 | ~1–2 ms, low priority since L1d already reaches ~4 ms |

### L4: structural compression (needs training; only if L1–L3 miss the target)

- Distill flow steps to 1–2 steps (consistency or shortcut models). This again interacts with DSRL.
- Fewer VLM layers (16 → 8) via layer pruning + BC distillation from P1.
- Lower image resolution, retrained.
- System level: async inference with real-time chunking (LeRobot's `rtc_processor` is already in `sample_actions`). This hides latency rather than cutting it. It matters for the real robot more than for sim eval.

## 6. Order, effort, decision points

1. **L0 harness + real payloads** (half a day).
2. **L1a–L1d** (1–1.5 days). They need no new packages, and the expected result is SmolVLA ~35–50 ms and ACT ~4 ms, bitwise. **Decision point:** if SmolVLA ≤ 33 ms (one tick) end to end, stop the latency work and move to the Intel export.
3. **L1e–L1g** (1 day). L1f needs the user's OK to install `triton-windows` into a cloned env.
4. **L2a / L2b** with the closed-loop gate (1 day of eval each).
5. **L3** only if a target below 20 ms is needed, for example real-robot RTC with tight margins.

## 7. Intel laptop: what carries over (not this round)

Measured by Linan on 2026-11-14/15 (Drive `HARDWARE_PROFILING.md`). Hardware: Core Ultra X9 388H (Panther Lake), Arc B390 Xe3 iGPU with 96 EU, NPU 5 (50 INT8 TOPS), 61 GiB unified memory.

- On the B390 with OpenVINO, SmolVLA takes 86–150 ms and ACT 10–11 ms. The NPU is useless for whole-policy SmolVLA (no compile in 25 min; vision only takes 276 ms). Keep the policy on the iGPU and put inspection on the NPU.
- Work from this plan that transfers:
  - Static shapes and constant-folded position ids (L1b is the same fix as the Intel `Bucketize` fold).
  - The split ONNX export (L3c).
  - FP8 and INT8 experience. INT8 (NNCF) has never been tried on the Intel side.
- The Intel GPU plugin's `Select` and `ClampFP16Output` reference kernels cost about 20 of the 86 ms. That is the Intel-side counterpart of L1e/L3c.
