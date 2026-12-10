# SmolVLA sort policy: post-training quantization study (L3 stage 1), 2026-12-10

Question: which layers of the served SmolVLA (P1, bf16) can be quantized, to which format, at what accuracy cost, and how much time that actually saves on the RTX 5090. The plan was PTQ first, then QAT only if needed.
Scripts and raw data: `F:/armigo/scratch/quant-2026-12-10` (`ptq_sweep.py`, `ptq_pass1.jsonl`, `ptq_pass2.jsonl`, `gpu_breakdown.py`, `breakdown_b{1,12}.json`, `fp8_gemm_bench.py`, `fp8bench_b{1,12}.json`).

## Method

- **Accuracy: simulated quantization.** The `nn.Linear` layers of one module group are wrapped. Weights, and optionally activations, are quantized and dequantized in fp32. The GEMM runs in fp32 (TF32 off) and the output is rounded to bf16, as a low-precision kernel with fp32 accumulation would return it. Everything else is the served path: bf16, CUDA graph. The run with nothing wrapped is bitwise equal to the reference.
- **Inputs:** the 200 real observations of the L1 study, each with its own seeded flow noise. The reference is the eager bf16 outputs.
- **Yardsticks:**
  - bf16 vs fp32: mean |Δa| 1.53 mrad, max 21.7.
  - Only the Linear layers in fp32 (`fp32:all`): mean 1.31, max 18.3. This is the floor for any perturbation of bf16-rounding size.
  - `torch.compile`: mean 1.50, max 22.8. It passed the closed-loop gate.
- **Formats:**

  | Name | Weights | Activations |
  | --- | --- | --- |
  | `fp8` | FP8 E4M3, per channel | per token, dynamic |
  | `fp8t` | FP8, per tensor | per tensor (what `torch._scaled_mm` supports on sm_120 / torch 2.11) |
  | `int8` | INT8, per channel | per token |
  | `fp8w` | FP8 | none (weight-only) |
  | `int4w` | INT4, groups of 128 | none (W4A16) |
  | `nvfp4w` | NVFP4 | none |
  | `nvfp4` | NVFP4 (W4A4: E2M1 values, blocks of 16, E4M3 block scale, fp32 tensor scale) | NVFP4 |

- **Speed:**
  - GPU kernel time per module group, split into Linear GEMMs and everything else. Measured by attributing profiler kernels to their launching op, at batch 1 and batch 12.
  - Real `torch._scaled_mm` FP8 GEMMs against bf16 on every recorded (M, K, N), timed as CUDA-graph replays.
  - The dynamic activation quantization, as one compiled kernel.

## Module groups

| Group | Linears | Params | M at batch 1 | Calls per inference |
| --- | ---: | ---: | --- | --- |
| SigLIP vision attn / mlp | 48 / 24 | 28 M / 57 M | 1 024 tokens per image, ×3 | once |
| connector | 1 | 12 M | 64 | once |
| VLM text attn / mlp (16 layers) | 64 / 48 | 39 M / 118 M | 241 (prefix) | once |
| action expert attn / mlp (16 layers) | 64 / 48 | 27 M / 71 M | 50 (some 241) | ×10 flow steps |
| small fp32 projections, end head | 8 | 2 M | – | kept as served |

## Accuracy: mean |Δa| vs served bf16, mrad (max |Δa| in brackets), end-step argmax agreement

| Group | fp8 | int8 | fp8w | nvfp4 | int4w | nvfp4w |
| --- | --- | --- | --- | --- | --- | --- |
| vis_attn | 1.78 (44), 0.91 | 1.50 (26), 0.91 | 1.65 (36) | 3.97 (82) | 4.30 (82) | 3.47 (83) |
| vis_mlp | 1.98 (33), 0.91 | 2.11 (38), 0.90 | 1.82 (23) | 4.58 (75) | 7.88 (197) | 3.84 (84) |
| conn | 1.42 (18) | 1.29 (20) | 1.35 (17) | 2.00 (46) | 1.92 (28) | 1.86 (38) |
| txt_attn | **5.21 (94), 0.80** | 5.99 (71), 0.79 | 3.52 (46), 0.80 | 19.4 (369) | 15.2 (222) | 11.8 (167) |
| txt_mlp | **6.34 (123), 0.79** | 5.07 (94), 0.82 | 4.14 (84), 0.83 | 19.3 (294) | 18.4 (229) | 12.2 (145) |
| exp_attn | 2.35 (21), 1.00 | 1.10 (11), 1.00 | 1.50 (10) | 9.03 (77) | 4.83 (31) | 5.57 (46) |
| exp_mlp | 1.54 (12), 1.00 | 0.92 (9), 1.00 | 1.28 (8) | 5.58 (38) | 4.56 (26) | 3.81 (24) |
| **all** | 8.28 (134), 0.76 | 7.88 (93), 0.79 | 5.92 (80), 0.76 | 29.6 (821) | 29.8 (419) | 20.3 (231) |

Combined vision, all 72 Linears:

| Format | Mean | Max | End-step agreement |
| --- | ---: | ---: | ---: |
| fp8 | 2.37 | 46 | 0.89 |
| fp8t (per tensor) | 2.31 | 50 | 0.91 |
| int8 | 2.25 | 38 | 0.90 |
| fp8w | 2.13 | 38 | 0.93 |

Per-layer scans:
- **Vision:** every one of the 12 layers alone gives 1.38–1.58 mrad. No layer stands out; the error builds up over depth.
- **Text, fp8w:** layers 0–3 are the sensitive ones (3.4, 2.8, 2.1, 1.8). Layers 4–15 give 0.6–1.2 each.

Findings:
1. **4-bit is out without retraining.**
   - INT4 g128, NVFP4 W4A4 and NVFP4 weight-only exceed the floor 3–15× in every group.
   - In the VLM text layers they reach 145–369 mrad, and the end-step agreement drops to 0.70–0.75.
2. **8-bit is close to the floor in vision, connector and expert.** Vision is 1.5–2.1 per group and 2.3 for all of it, against 1.3–1.5. The expert's end-step head is untouched (agreement 1.00).
3. **The VLM text layers are the sensitive part, mainly layers 0–3, and even with FP8 weight-only.** The prefix feeds both the expert's cross-attention and the end head, which explains the drop in end-step agreement.
4. **Per-tensor FP8 is as accurate as per-channel / per-token here** (vision 2.31 vs 2.37). So the scaling mode that runs natively on this GPU loses nothing.

## Speed: where the time is, and what FP8 GEMMs actually save

GPU kernel time of one eager inference (profiler on; the CUDA graph runs the same kernels without launch gaps):

| | batch 1 | batch 12 |
| --- | ---: | ---: |
| total kernel time | 36.7 ms | 121.5 ms |
| vision encoder (of which Linear GEMMs) | 10.0 (4.6) | 64.6 (31.4) |
| prefix rest, i.e. text layers (GEMMs) | 3.0 (1.0) | 11.8 (5.2) |
| 10 denoise steps of the expert (GEMMs) | 23.6 (8.1) | 42.9 (11.9) |

FP8 GEMM against bf16 per call (µs, CUDA-graph replay, per-tensor scales; row-wise `_scaled_mm` scaling raises "not supported on your device"):

| Shape (M × K → N) | bf16 | FP8 |
| --- | ---: | ---: |
| vision 1024×768→3072 | 37.7 | **16.3** |
| vision 1024×3072→768 | 32.9 | **19.3** |
| vision 1024×768→768 | 10.8 | **6.6** |
| text 241×960→2560 | 8.4 | 5.3 |
| text 241×960→960 | 7.6 | 12.4 |
| expert 50×720→960 | 4.7 | 13.4 |
| expert 50×2048→720 | 5.4 | 11.2 |

FP8 only wins for large M. For the expert's M = 50 and most text shapes, cuBLASLt's FP8 kernels are slower than bf16 on this card.

Net saving per inference = bf16 GEMM time − (FP8 GEMM + compiled activation quantization), summed over all calls:

| Group | batch 1 | batch 12 |
| --- | ---: | ---: |
| vision attn + mlp | **−1.5 ms** | **−12.3 ms** |
| text | +0.5 ms (slower) | −2.1 ms |
| expert | +7.5 ms (slower) | +3.1 ms (slower) |
| connector | 0 | −0.1 ms |

## Conclusions

1. **Batch-1 latency: quantization is not worth it.**
   - The only group FP8 speeds up is vision, and it saves about 1.5 ms of the ~19 ms graph + compile inference (≈ 8 %). That is before any extra epilogue or fusion loss, and the price is 2.3 mrad mean / 46 mrad max of extra action error.
   - The expert dominates batch-1 time, but its GEMMs (M = 50, about 1 120 calls of 3–6 µs) are bound by launch latency, not compute. Lower precision makes them slower.
2. **Batch-12 eval throughput: FP8 on vision is the only clear win.** It saves about 12 ms per batch-12 call (plus 2 ms if text layers 4–15 are added), roughly 10–15 % of a batch-12 inference (an estimate: the compiled batch-12 time was not measured; the eager kernel total is 121 ms, and compiled batch 8 is 64 ms). It would still have to pass the closed-loop gate (Tier B, dev400c). Its open-loop error (2.3 / 46 mrad) is about 1.5× that of `torch.compile`, which passed.
3. **QAT is not warranted.**
   - The layers that lose accuracy at 8 bit (text, expert) are the ones where 8 bit gains nothing at batch 1.
   - Where 8 bit gains (vision), PTQ is already near the floor.
   - QAT would only matter for 4 bit, which needs the BC retrain plus DSRL retrain, and whose kernels do not pay at these matrix sizes.
4. **Better levers for batch-1 latency than precision:**
   - Fewer, larger GEMMs in the expert: fused QKV and fused gate/up projections cut the ~1 120 tiny GEMM launches by about 40 %. Not necessarily bitwise.
   - The non-GEMM half of the time: attention, norms, elementwise. That is what L3c (TensorRT) attacks.
