# SmolVLA RTX 5090 latency round: acceptance standard and status (2026-12-11)

This round reduced SmolVLA batch-1 inference latency on the RTX 5090 without costing sort success. Linan agreed the standard below on 2026-12-11.

## Acceptance standard

1. **Tier A: numerically unchanged.**
   - Open-loop outputs must be bitwise identical to the reference, and the unit tests must pass.
   - No closed loop is needed.
2. **Tier B: numerics change.** The gate is the deployed configuration, P1 + DSRL det.
   - Run a paired comparison on dev400c against a reference on the same renderer.
   - The McNemar-paired 95 % CI lower bound must be ≥ −2 pp.
   - A numerics-only change with the same weights (compile, fused kernels) passes on dev400c alone.
   - A change of weights (distilled student) must also pass confirm400 over salts 0 / 1 / 3, pooled.
3. **P1 alone is recorded, not gated.**
   - Report its paired Δ and CI as a known gap.
   - One 400-layout run cannot resolve 2 pp: two identical P1 runs on the 5090 score 333 and 339, with a CI lower bound of −4 pp.
   - Any decision that rests on P1 alone needs at least two runs, pooled.
4. **Eval contract.**
   - MuJoCo renders on the RTX 5090. `--require-renderer` is on, and `gl_renderer` is recorded per layout.
   - References must come from the same renderer.
   - The "identical per layout" gate is retired on the 5090: only 36 / 400 layouts are identical between two equal runs.
   - The 12-09 iGPU references (331 / 372) are not used as controls.
5. **Latency.** Measure batch-1 end to end on an idle GPU (`nvidia-smi`), with interleaved A/B in one process.

## Status

| Item | b1 latency | Tier | Deployed-config gate | Verdict | Where |
| --- | ---: | --- | --- | --- | --- |
| CUDA graph (`--cuda-graph`) | 185 → 34 ms | A | 400 / 400 identical (iGPU era) | accepted | 6e802c6 |
| Binary transport | overhead 14 → 1.7 ms | A | bitwise | accepted | c741074 |
| hoist-kv / fuse-proj | compile 18.65 → 16.77 ms | A | bitwise (fuse-proj: b ≥ 2) | accepted | 840bca4 |
| `--compile` | ~17 ms with hoist / fuse | B | 332 vs 331 (iGPU era) | accepted | 6e802c6 |
| `--fused-expert` (no compile) | 19.4 ms | B | DSRL 372 vs 373, CI lower bound > −2 pp | accepted; P1 alone −1 to −3 pp | `SMOLVLA_FUSED_EXPERT_RESULT_2026-12-10.md` |
| S5 distilled student (10 → 5 steps) | ~13 ms expected (compile) | B, weights changed | dev400c DSRL 372 vs 373, −0.25 pp [−1.7, +1.2]. confirm400 salts 0/1/3 pooled: 1117 vs 1121 / 1200, −0.33 pp, Newcombe [−1.11, +0.42]. P1 alone 323 vs 333 / 339 | **accepted** | 2e31b4f (`claude/smolvla-step-distill-8b3bf5`), plan §11–13 |
| fused + S5 + DSRL combined | not measured | B | dev400c 369 vs DSRL 373: 2 / 6, −1.0 pp, Newcombe [−2.74, +0.60], bootstrap [−2.5, +0.25], p = 0.29. Against S5 + DSRL 372: 1 / 4, Newcombe [−2.25, +0.63] | **not accepted** (CI lower bound below −2 pp; not significantly worse either) | `F:/armigo/scratch/fused-s5-2026-12-11` |

## Defaults

- **Server and eval default:** `--cuda-graph` plus binary transport.
  - `--fused-expert` needs the Triton env (`E:/il/lerobot-cuda-triton`).
  - `--compile` gives about the same latency. Pick one of the two.
- **S5 student:** passed both gates and can serve as the deployed expert with P1's VLM, end head and DSRL actor, under `--cuda-graph`, which is what was gated. S5 with `--compile` has not been closed-loop tested.
- **Do not combine S5 with `--fused-expert`.** That combination did not clear the gate: 369 vs 373 on one dev400c run. Each change passes alone, and the two small numeric shifts may stack. Settling it needs a confirm400 run over 3 salts, about 30 minutes; until then the two stay separate options.
