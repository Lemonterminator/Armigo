# SmolVLA sort policy: flow step distillation (10 → 1–2 Euler steps), plan 2026-12-10

Status (2026-12-11): **the 5-step student S5 passes every gate in its deployed configuration, S5 + the unchanged DSRL actor.**
- On confirm400 (salts 0/1/3 pooled, 1200 pairs) it reaches 93.08 % vs 93.42 % for 10-step DSRL. The difference is −0.33 pp, 95 % CI [−1.11, +0.42]. See §13.
- The bare S5 fails dev400c, at −2.5 to −4 pp. Bare-policy numbers are recorded only; they are not a gate (§12).
- Run A (S = 2) failed Tier 0 (§10).
- Checkpoint: `F:/armigo/scratch/step-distill-2026-12-10/s5_run1/last`.

§1–§9 are the original plan; results follow in §10–§13.

Context:
- [SMOLVLA_LATENCY_RESULT_2026-12-09.md](SMOLVLA_LATENCY_RESULT_2026-12-09.md) and the corrected stage split (2026-12-10, `F:/armigo/scratch/latency-5090-2026-12-09/split/`: `ek_compile_hf.json`, `mat_hf_*.json`). The latest batch-1 baseline is `--cuda-graph --compile=default --hoist-kv --fuse-proj` (the fast-expert flags are uncommitted, on `claude/nice-tesla-eedce1`):
  - 16.7 ms for one whole call;
  - the 10 Euler steps take 0.69 ms each, about **6.9 ms (41 %)**;
  - the prefix (vision + VLM) takes about 9.8 ms (59 %);
  - max-autotune compile: 15.6 ms for the whole call.
  - An earlier split said 12 ms (57 %) for the expert. That was too high: its timing events broke the compile fusion, and it ran without hoist.
- Running P1 with 5 steps without distillation failed the closed-loop gate: dev400c 311 vs 331, McNemar p = 0.0055.
- [SMOLVLA_SORT_DSRL_RESULT_2026-12-06.md](SMOLVLA_SORT_DSRL_RESULT_2026-12-06.md): the DSRL actor steers the first 6 dims of the flow noise of the frozen P1.

Code:
- `src/digital_twin_armigo/vla/step_distill.py`: objective, teacher snapshot, prefix cache, noise sampler, metrics.
- `scripts/vla/sort_step_distill.py`: trainer. Runs in `E:/il/lerobot-cuda`.
- `tests/vla/test_vla_step_distill.py`: tiny model, CPU, 6 tests.
- `scripts/vla/sort_paired_compare.py`: paired dual-success gates for sort_eval arms: per-salt and pooled McNemar, Newcombe CI and layout bootstrap.

## 1. What has to be preserved

The 10-step ODE defines more than a distribution. It is a fixed map from a noise z (50 × 32; dims 6–31 are padding) to an action chunk:

> a = Φ₁₀(o, z)

Two things rely on this map:

1. **P1's closed loop.** Its outputs are tuned to the map, including EMA chunk blending and the stop-commit rule. At 5 steps the map moves by 3.6 mrad on average and 32 mrad at most, and dual success drops 5 pp.
2. **The DSRL actor.** It is a SAC actor in noise space. It picks w = z[:, :6] from the pooled prefix plus a low-dim vector, and it learned which w gives good actions **under Φ₁₀**.

So the student must keep both properties:

> Φ_S(o, z) ≈ Φ₁₀(o, z) **for each z**, including the bounded latents the actor emits.

A matching *distribution* is not enough. A student that samples the same action distribution through a different map would keep P1's success rate on average, but it would scramble the actor.

## 2. Methods considered

| Method | Training cost | Quality at 1–2 NFE | Keeps the z → a map of *this* teacher? | Fit here |
| --- | --- | --- | --- | --- |
| **Direct trajectory distillation** (Luhman & Luhman 2021; the distillation stage of InstaFlow / rectified flow) | One stage. Each pair costs 10 teacher expert passes (no grad) plus S student passes. | Good when the map is smooth and low-dimensional. Images get blurry at 1 step; our 50 × 6 chunks are much easier. | **Yes, by construction.** The loss is ‖Φ_S(o, z) − Φ₁₀(o, z)‖ for the same z. | **Chosen** |
| Progressive distillation (Salimans & Ho 2022) | log₂ rounds (10 → 5 → 2.5?). 10 is not a power of two, so it needs a re-gridded teacher. Each round is a full training run. | Good at 2–4 steps; 1 step is harder. | Yes, but errors compound over rounds. | Fallback for 2 steps only (§8) |
| Consistency distillation / consistency policy (Song 2023; Prasad 2024) | One stage, but with an EMA target, a step schedule and a metric; many knobs. | Usually below the teacher at 1 step, better at 2–4. | Approximately. Local self-consistency anchors only the end point, and the error accumulates along the trajectory. | Not first. More tuning than the direct loss for no extra guarantee. |
| Shortcut models (Frans 2024) | Needs a step-size input (new embedding; changes `embed_suffix`, the server and the CUDA-graph runner). Usually trained from scratch. | Good. | Only if the self-consistency targets come from the teacher. Mixing in data flow-matching pulls the map towards the data coupling, which changes it. | No: architecture change, weaker map guarantee |
| Reflow / 2-rectified flow (Liu 2022) | Generate (z, Φ₁₀(z)) pairs, then retrain flow matching on straight lines between them. 1-step quality still needs a final distillation stage. | 1-step alone is not enough. | Yes on the coupling, since pairs come from the teacher. The 1-step map then needs distillation anyway. | Fallback: initialise from a reflowed expert if the direct loss plateaus |
| MeanFlow (Geng 2025) | Second time input plus a JVP through the expert (attention with a KV cache; `torch.func.jvp` support is uncertain). Normally from scratch. | Strong 1-NFE results on images. | Not anchored to the teacher unless distilled. | No: highest cost and risk |

**Choice: direct pointwise trajectory distillation**, with the student kept in the teacher's own parameterisation, a velocity field v(x, t) integrated by LeRobot's `sample_actions` with S steps:

- **The map is the loss.** It is exactly the property DSRL needs, and there is no extra hyperparameter (EMA target, step-size embedding) between the loss and that property.
- **No inference change.** S-step Euler is what `sort_policy_server.py --num-steps S` already runs. The CUDA graph and `torch.compile` take `config.num_steps` as is. A student checkpoint is an ordinary `SmolVLAWithEndHead` checkpoint with `num_steps = S`.
- **Cheap.** The action space is small (50 × 6 used dims), the teacher shares the frozen prefix with the student, and one observation serves K noises.
- **Initialisation.** The student starts at Φ_S of P1, which is the undistilled S-step map. Its gap to Φ₁₀ is known and already moderate (13 mrad mean at 2 steps).

Known risk: a 1-step map of a curved ODE can be hard to fit (the "blurry" failure). Three things mitigate it:
- the 2-step student is the primary target and 1 step the stretch goal;
- the segment loss below;
- the fallbacks in §8.

## 3. Method details

### Objective (normalised action space, MSE)

The student grid is t_k = 1 − k/S. The teacher states x^T_{t_k} are read off its 10-step trajectory at stride 10/S, so S ∈ {1, 2, 5}.

- **final**: ‖Φ_S(o, z)[:, :, :6] − x^T_0[:, :, :6]‖². It back-propagates through the student's own S-step chain, so the student is trained on the states it actually visits.
- **seg** (S > 1, teacher-forced): Σ_k ‖x^T_{t_k} + Δt·v_θ(x^T_{t_k}, t_k) − x^T_{t_{k+1}}‖² / S.
  - All 32 dims count at intermediate states, because every dim feeds the next step.
  - At the last state only dims :6 count, the dims the model actually outputs.
  - Each student step thus becomes a 1-step distillation of 10/S teacher steps. This makes the step-1 velocity meaningful on its own, and the student can still be run at a different S as a diagnostic.
- Default weights: final 1, seg 1. For S = 1 the two coincide.
- `--chunk-early-steps/weight` (off by default) can up-weight the first chunk positions, the ones executed before the next replan.

### What trains

Only the action expert trains: `lm_expert`, `action_in_proj`, `action_out_proj` and `action_time_mlp_in/out`, 99.8 M parameters. The following stay frozen:
- vision encoder, VLM and `state_proj` (BC trained `state_proj`; here it is frozen on purpose);
- End-Step Head.

Consequences, all checked by tests:
- The prefix KV cache, the end-step probabilities and the pooled prefix are **bitwise** those of P1. The DSRL actor's input features are therefore unchanged; only the map Φ changes.
- The KV cache holds only VLM keys and values. The expert applies its own k/v projections after reading the cache. One prefix pass per observation therefore serves both teacher and student; the teacher is just a frozen copy of the expert modules, swapped in.
- Training more than the expert cannot help the map and would break the DSRL features.

### Teacher

- **Online**, no grad, under the same numerics as serving: VLM weights in bf16, bf16 autocast, LeRobot's Euler arithmetic. Test: the teacher trajectory equals `predict_chunk` bitwise on CPU.
- Online beats an offline cache here:
  - its marginal cost is only the 10 no-grad expert passes (measured split in §6);
  - each step draws fresh noise, so there are unlimited pairs;
  - image augmentation stays possible.
- The **held-out set is cached offline** (`val_teacher.pt`: noise, DSRL mask and teacher x₀). It is keyed by teacher path, observation indices, noise hash and precision, and reused across runs.

### Observations

- The sort BC set `datasets/train512` (208 k samples), loaded by the same `SortCarryDataset` as `sort_bc_train.py`.
- The last 16 episodes are held out.
- GPU augmentation is on by default (`StudentImageAugmentor`). The teacher target is computed on the same augmented image, so every pair is exact.
- These are expert-demo states. The closed loop visits P1's (and DSRL's) own states. If the open-loop gates pass but the closed loop fails, the first fallback is to add on-policy states (§8).

### Noise

- Half of the pairs use plain N(0, I) noise over all 32 dims: P1's own `noise_seed` path.
- The other half replace dims :6 with DSRL latents, as `build_request_noise` does with `noise_latent`. The latents are drawn from recorded actor outputs `w`: the `trans/*.npz` files of `dsrl/run2`, with `--latent-pool` globs. If no pool is given, they are synthetic 1.5·tanh(N(0, σ²)).
- The deterministic actor's outputs lie inside the support of the stochastic rounds' `w`. The plan uses the late rounds (`round-05*`).

## 4. Training configuration (defaults of `sort_step_distill.py`)

| Item | Value |
| --- | --- |
| Teacher / init | P1 `F:/scratch/smolvla-sort-2026-12-02/bc_v3/bc_base_train512_10k/last` |
| Student steps | 2 (run A), 1 (run B) |
| Trainable | 99.8 M parameters (action expert only) |
| Batch | 32 observations × 4 noises = 128 pairs per step, in micro-batches of 64 (gradient accumulation, `--micro-batch`) |
| Optimiser | AdamW β = (0.9, 0.95), lr 5e-5, warm-up 200, cosine to 5 %, grad clip 1.0, wd 0 |
| EMA | 0.999; `last` = EMA weights, `last-raw` = raw |
| Steps | 6 000 (768 k pairs, 192 k observation draws ≈ 0.9 epoch of the 205 k training samples). Validation every 500 steps allows an early stop once Tier 0 passes. |
| Loss | final 1 + seg 1 |
| Noise | `--dsrl-frac 0.5 --latent-pool "<R>/dsrl/run2/round-05*/trans/*.npz"` |
| Validation | 128 held-out observations × 4 noises (half DSRL), every 500 steps |
| Workers | 12 (BC was decode-bound: 54 % data wait at 4 workers) |

## 5. Gates and evaluation

### Tier 0: open loop on the held-out pairs (cheap, before any closed loop)

Reference points from the latency study (mean / max |Δa| of P1 at S steps vs 10 steps, 200 inputs):
- compile vs eager: 1.5 / 23 mrad. This **passed** the closed-loop gate.
- 5 steps: 3.6 / 32 mrad. This **failed** (−5 pp).
- 2 steps: 13.0 / 99 mrad.

Gate to go to closed loop (pre-registered), on `meanabs_rad_all_mean` of the EMA student:
- **≤ 2.0 mrad**: just above the compile noise floor and well below the failed 5-step map;
- **and** `meanabs_rad_dsrl_mean` ≤ 2.5 mrad, so the DSRL-latent half is not left behind.

The trainer also prints the undistilled `teacher_{1,2,5}step` baselines on the same pairs. The 5-step row is the scale of the failed map.

### Tier 1: dev400c salt 0, closed loop

- Same protocol as the latency study (`run_arm.sh`): batched pad-to-max × 12, EMA 0.35, stop-commit K = 15, `--cuda-graph`.
- **Server mode:** eager-equivalent graph. Compile only after the arm passes, as in L2.

| Arm | Policy | Steps | Reference |
| --- | --- | ---: | --- |
| P1-10 (control, existing) | P1 | 10 | **331**/400 (A0, graph) |
| P1-5 (existing) | P1 | 5 | 311/400: the failure we must beat |
| D-10 (control, existing) | P1 + DSRL det | 10 | **372**/400 (D10, graph) |
| **S2** | student-2 | 2 | vs P1-10 |
| **S2+DSRL** | student-2 + the **unchanged** DSRL actor `actor_run2_final.npz`, det | 2 | vs D-10 |
| S1, S1+DSRL | student-1 | 1 | same, if Tier 0 passes for S = 1 |

**Statistics** (as in L2):
- per-layout paired dual success against the control;
- exact McNemar p, gained/lost counts, and a Newcombe 95 % CI of the paired difference (`scripts/vla/confirm_stats.py` method);
- **non-inferiority margin −2 pp**: pass if the lower CI bound is > −2 pp.
- A significant loss (p < 0.05, Δ < 0) fails outright, as the 5-step arm did.

### Tier 2: confirm400

Only arms that pass Tier 1 go on:
- confirm400, salts 0/1/3 pooled (1 200 layouts), against the same controls: P1 82.2 %, DSRL 92.75 %;
- same −2 pp margin, one run per salt, no further selection.

### DSRL transfer experiment (the key question)

1. **Open loop, per z.** On the held-out pairs, the DSRL half of `val` measures ‖Φ_S(o, w ⊕ z_rest) − Φ₁₀(o, w ⊕ z_rest)‖ directly.
   - The latent-pool rows are the actor's own outputs, but on other observations.
   - **On-policy latents.** Run the det actor through the student server with `sort_eval.py --transitions-dir`. This already logs (pooled features, low-dim obs, w) per decision, but not the images.
     - Those w go into the pool for a re-distillation if needed.
     - The exact per-(o, w) error needs a small **shadow-teacher option in the policy server**, not written yet: about 30 lines in `sort_policy_server.py` that keep an `ExpertSnapshot` of P1, evaluate Φ₁₀ on the same request and log |Δa|.
2. **Closed loop.** S2+DSRL vs D-10 on dev400c, with the actor file **unchanged**. Decision:
   - non-inferior (≥ −2 pp), and the actor's gain over the student alone (S2+DSRL − S2) stays ≥ 70 % of today's +10 pp → **transfer works, no retraining**;
   - S2 passes but S2+DSRL fails → the map moved where the actor operates. Then:
     - (a) raise `--dsrl-frac` and add the on-policy latents from step 1 to the pool, re-distil from the current student (cheap);
     - (b) fine-tune the actor on the student with a few DSRL rounds, warm-started from run2. The feature dimension does not change, since the prefix is frozen. `dsrl_sort_train.py` needs two small additions first: a `--ckpt` (P1 is hard-coded as `P1_CKPT`) and a warm start from `run2/state.pt` (it refuses to resume today). `--seed-replay` already pre-fills the replay buffer;
     - (c) at worst, retrain DSRL from scratch on the student.
3. Expected side effect worth recording: `last_pooled_prefix` is bitwise unchanged, so any drift comes from Φ alone, not from the actor's inputs.

## 6. Compute and time estimates

Measured on the RTX 5090 with real P1 and train512 (`F:/armigo/scratch/step-distill-2026-12-10/gpu_smoke_s2c`), S = 2, 8 observations × 4 noises = 32 pairs per step, 12 steps.

**Caveat:** another session's closed-loop eval (a policy server plus 12 MuJoCo workers) shared the GPU at 87–100 % utilisation the whole time. The times are upper bounds.

| Phase (32 pairs, one micro-batch) | Time per step |
| --- | ---: |
| data (2 workers, 8 obs) | 0.18 s |
| prefix (vision + VLM, no grad, 8 obs) | 0.22 s |
| teacher (10 Euler steps, no grad) | 1.06 s |
| student (2-step chain + 2 seg steps, fwd + bwd, AdamW, EMA) | 0.98 s |
| **steady state** | **≈ 2.3 s/step** |
| peak allocated | 9.8 GiB |

Findings:
- **The expert work is launch-bound, not FLOP-bound.** A 10-step teacher pass over 32 chains costs about the same as LeRobot's eager inference over 1 chain (eager b1: 185 ms for the whole predict, of which roughly 15 ms per denoise step). Larger micro-batches are therefore almost free in time. Their limit is memory: 256 pairs in micro-batches of 64 peaked at 18.9 GiB allocated.
- **Do not run it next to a closed-loop eval.** The first smoke attempt at 256 pairs/step ran beside that eval and took 70–90 s/step. The GPU's 32 GB was full, so allocations spilled into shared system memory.

Projection for the default configuration (128 pairs = 2 micro-batches of 64, 32 observations, idle GPU):
- projected roughly 3–5 s/step, so 5–8 h for 6 000 steps per run. **Measured in run A** (idle GPU, 2026-12-10 08:21 UTC): 1.14 s/step and 18.4 GiB peak, so **≈ 2 h per run**. The contended smoke run overstated the cost about 4×;
- one run per S (S = 2 first, S = 1 second): one overnight each, or both in one overnight if run A passes Tier 0 early.

First action of run A: a 50-step `--profile` probe on the idle GPU, to fix `--micro-batch` (64 or 128) and confirm the s/step. If it is above 6 s/step, apply one of these speed-ups before the long run:
- (i) run the teacher's no-grad 10-step loop under a CUDA graph. That is a new runner for the denoise loop only; `smolvla_cuda_graph.py` is busy in another session;
- (ii) precompute the teacher offline with the graph + compile server path (b8 64 ms) for a fixed (observation, noise) set. This drops augmentation and fresh noise.

Signal from the smoke run. Held-out 128 pairs, 2-step mean |Δa| vs the teacher's 10 steps:
- undistilled P1: **12.7 mrad**;
- after 12 steps at warm-up lr ≤ 3 × 10⁻⁶ (raw weights): **9.5 mrad**;
- EMA weights: 12.7, unchanged, as expected for an EMA at step 12.

The undistilled baselines on these pairs reproduce the latency study's open-loop numbers (2 steps 12.7 vs 13.0 mrad, 5 steps 3.58 vs 3.6 mrad), which checks the metric. The DSRL half of the pairs behaves like the plain half (2-step baseline 12.4 vs 12.7 mrad).

Closed loop: about 19 min per dev400c arm (graph server, 1 130 s in L2). Tier 1 has 2–4 new arms, so 40–80 min. Tier 2: 3 salts × 2 arms × ~19 min ≈ 2 h, less with `--compile`.

### What distillation buys (batch 1, model time)

| Server | 10 steps | 2 steps | 1 step |
| --- | ---: | ---: | ---: |
| graph + compile default + hoist/fuse (0.69 ms per step) | 16.7 ms | ≈ 11.2 ms (−5.5, −33 %) | ≈ 10.5 ms (−6.2) |
| same, if a persistent expert megakernel halves the step cost (assumption, ~0.35 ms per step; under study in another session) | ≈ 13.3 ms | ≈ 10.5 ms (−2.8) | ≈ 10.2 ms (−3.1) |

- The floor is the prefix (vision + VLM, ≈ 9.8 ms), which distillation does not touch. The saving shrinks as the per-step cost falls: the faster the expert kernels get, the less distillation is worth.
- Against an end to end of ≈ 19.8 ms (compile + hoist/fuse + binary transport), 2 steps save about 28 % (19.8 → 14.3 ms). With a megakernel they save about 17 % (16.4 → 13.6 ms).
- Batched serving (b8/b12 eval servers) gains more in absolute terms: the expert cost grows with the batch there, while the prefix is already amortised. It should be re-measured on the eval server before eval wall-time savings are claimed.
- Decision rule: the training cost (two overnight runs, about 2 GPU-hours of closed loop) is worth paying if the real-robot target is < 12 ms model time, or if eval wall time matters. If the megakernel lands first and 13 ms is enough, distillation drops to optional. Its value is then the 1–2 ms on the expert, plus robustness to batch size.

## 7. Smoke tests done

- `tests/vla/test_vla_step_distill.py` (CPU, tiny model, 5 tests, ~7 s):
  1. The teacher trajectory equals `predict_chunk` bitwise; teacher grid states; cache `repeat_interleave`; rejects a non-dividing S.
  2. Only expert parameters get gradients. After an update, every frozen parameter, the end-step probabilities and the pooled prefix are bitwise unchanged, actions change, and the teacher snapshot still reproduces the original outputs.
  3. 40 Adam steps on a fixed batch at least halve the 1-step error vs the teacher; the teacher at 10 steps has error exactly 0.
  4. Noise sampler: deterministic, DSRL rows bounded by 1.5, pool rows used verbatim; latent-pool loader.
  5. End-to-end script on an in-memory dataset:
     - trains 6 steps with EMA and saves `last` / `last-raw` with `num_steps = 2` and `input_contract = v3`;
     - reuses the val cache in a second run;
     - `sort_policy_server.load_sort_model` loads the student, which predicts with 2 steps (and with 1 after `set_num_steps`). Its end-step probabilities equal the teacher's.
- GPU smoke on real P1 + train512, 12 steps (§6). Then the saved `gpu_smoke_s2c/last` (a smoke checkpoint, not for evaluation):
  - loads through `sort_policy_server.load_sort_model` with default `num_steps = 2`;
  - `SmolVLAGraphRunner` output equals eager bitwise at 2 and at 1 step (6/6 inputs each; `server_check.json`);
  - `sort_policy_server.py --ckpt … --cuda-graph` starts and reports `num_steps: 2`, `cuda_graph: true`, contract v3 on `/health` (`ready.json`).

## 8. If it fails

In order of cost:

1. **Open loop fine, closed loop fails** (covariate shift). Add on-policy observations:
   - record frames of P1 / DSRL / student rollouts on train starts (not dev400c);
   - distil on them with the teacher's targets, i.e. a DAgger-style distillation with the teacher as labeller.
   - The trainer takes any `SortCarryDataset`-shaped root, so this needs only a recorder.
2. **Plateau above the Tier 0 gate at S = 2.**
   - Longer training and a larger K.
   - lr 1e-4.
   - `--chunk-early-weight 2` on the first 10 positions.
   - Seg-only warm-up, then final.
3. **Still above the gate.**
   - Progressive two-stage 10 → 5 → 2 or 10 → 5 → 1: distil to 5 steps first (`--student-steps 5`, a smaller gap), then use that as the teacher (`--teacher-ckpt <5-step student> --teacher-steps 5`; 2 does not divide 5, so either go 5 → 1, or re-grid).
   - Or a reflow stage: flow matching on straight (z, Φ₁₀(z)) pairs, then this distillation from the reflowed expert.
4. **S = 1 fails, S = 2 passes.** Ship S = 2. The expected latency:
   - with compile + hoist/fuse, b1 ≈ 16.7 − 8 × 0.69 ≈ 11.2 ms model time (1 step: ≈ 10.5 ms);
   - with the graph alone, 17.0 ms (measured for 2 Euler steps in L2).
5. **The DSRL actor does not transfer** (§5, transfer experiment). Re-distil with on-policy latents, or fine-tune the actor on the student.
6. **Nothing passes.** Keep 10 steps and use the existing latency work instead (CUDA graph + compile + fast expert + binary transport ≈ 20 ms end to end).

## 9. Commands

```
# Tier 0 run A (S = 2), lerobot env
R=F:/scratch/smolvla-sort-2026-12-02; D=F:/armigo/scratch/step-distill-2026-12-10
E:/il/lerobot-cuda/Scripts/python.exe -u scripts/vla/sort_step_distill.py \
  --teacher-ckpt $R/bc_v3/bc_base_train512_10k/last --dataset $R/datasets/train512 \
  --out $D/s2_run1 --student-steps 2 --latent-pool "$R/dsrl/run2/round-05*/trans/*.npz" \
  --val-cache $D/val_teacher_128x4.pt
# run B (S = 1): same with --student-steps 1 --out $D/s1_run1 (shares the val cache)

# Tier 1 closed loop: the student checkpoint replaces P1 in run_arm.sh (its default num_steps is the student's)
bash F:/armigo/scratch/latency-5090-2026-12-09/l2/run_arm.sh s2 2 0 --ckpt $D/s2_run1/last   # see note
```

Note: `run_arm.sh` hard-codes P1's `--ckpt`. For student arms, copy it with the checkpoint as a parameter. A later `--ckpt` on the command line overrides argparse's earlier value, but the copy is clearer.

Tests:

```
PYTHONPATH="src;tests" E:/il/lerobot-cuda/Scripts/python.exe -m pytest tests/vla/test_vla_step_distill.py
```

## 10. Run A result (S = 2, 2026-12-10 08:20–10:16 UTC)

The user approved training after the fused-expert closed-loop test (relayed by the parent session). Run A used the §4 defaults, with EMA 0.999 and no warm-up. Data: `F:/armigo/scratch/step-distill-2026-12-10/s2_run1` (`metrics.jsonl`, `final_summary.json`, checkpoints `step-00{1..5}000` (EMA), `last` (EMA), `last-raw`).

- 6 000 steps took 1 h 54 min: 1.14 s/step, peak 18.4 GiB, GPU otherwise idle.
- Time split: teacher 2 612 s, student 2 689 s, prefix 1 265 s, data 172 s.

Held-out 128 pairs (half DSRL latents), 2-step output vs the teacher's 10 steps, in mrad:

| Step | raw mean \|Δa\| | raw first-action max | raw chunk max | EMA mean \|Δa\| | relative drift from P1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (undistilled 2 steps) | 12.8 | 21.8 | 56.7 | 12.8 | 0 |
| 500 | 5.4 | 10.4 | 25.3 | 11.4 | 1.0 % |
| 1 000 | 7.2 | 13.3 | 34.9 | 12.3 | 1.4 % |
| 2 000 | 4.3 | 8.7 | 19.5 | 16.3 | 1.9 % |
| 3 000 | 3.7 | 6.6 | 17.8 | 19.6 | 2.1 % |
| 4 000 | 3.4 | 6.8 | 16.8 | 21.7 | 2.3 % |
| 5 000 | 3.2 | 6.0 | 15.3 | 22.8 | 2.3 % |
| **6 000** | **3.14** (DSRL half 3.08) | **5.9** | **15.3** | 23.3 | 2.3 % |
| reference: undistilled 5 steps (failed closed loop, −5 pp) | 3.5 | 6.2 | 16.2 | – | – |

Findings:

1. **Tier 0 not passed.** 3.14 mrad is above the pre-registered 2.0 mrad. The student is on par with the undistilled 5-step map, the one that lost 5 pp in closed loop. So a closed-loop run of this checkpoint would most likely fail too, and it was not started.
   - The curve flattened from step 4 000 on (3.4 → 3.1), once the learning rate decayed. The plateau is in the optimisation or capacity, not in the training length.
2. **The DSRL half behaves like the plain half throughout** (3.08 vs 3.14 at the end). The map is fitted equally well where the actor operates, which is the property §1 asked for.
3. **The EMA got monotonically worse** (11 → 23 mrad, above the undistilled 12.8), while the raw weights improved.
   - The EMA update itself is correct: on the tiny model, decay 0 reproduces the raw weights and outputs bitwise.
   - At decay 0.999 the initial weights are only 8 % of the EMA by step 2 500. So "interpolating towards the init" does not explain it alone. The likely cause is a curved trajectory, whose average falls off the low-loss valley.
   - **Interpolation diagnostic** (`s2_run1/interp_diag.json`, held-out 2-step mean |Δa| at α = 0 / 0.25 / 0.5 / 0.75 / 1):
     - P1 → raw: 12.8 / 10.9 / 8.4 / 5.4 / 3.1;
     - raw → EMA: 3.1 / 6.6 / 12.1 / 17.7 / 23.3;
     - P1 → EMA: 12.8 / 15.0 / 17.6 / 20.5 / 23.3.
   - All three paths are monotonic, with no barrier, so the "curved path, the average falls off the valley" explanation is wrong.
   - Weight geometry (expert parameters only):
     - |raw − P1| = 6.0, |EMA − P1| = 2.2, cos(raw − P1, EMA − P1) = 0.48.
     - Per tensor, the EMA follows the raw displacement for `k_proj` / `v_proj` (ratio 0.57, cos 0.72) and the action projections / time MLP (ratio 0.96, cos 0.999).
     - It barely follows the MLP and `q_proj` / `o_proj` (ratio ≈ 0.16, cos ≈ 0.42).
   - So the raw weights move in the MLP / q / o directions in ways that keep changing over time and look like noise to the EMA. These directions are coupled to the consistent k/v and projection drift. The EMA keeps the consistent drift and averages away its counterpart, and that combination is worse than P1.
   - **Use `last-raw`**, or `--ema-decay 0`. `--ema-warmup` was added, but it does not address this. A lower learning rate and more pairs per step (B1) should reduce the wandering.
   - Side finding: the expert's RMSNorm weights are stored in bf16 and are all exactly 1.0, in P1 and in both students. In bf16, AdamW steps of size lr ≈ 5e-5 at 1.0 round away, so they never train. This is a LeRobot property, harmless here.

### Next options (cost on an idle 5090)

| Option | Expected effect | Cost |
| --- | --- | --- |
| **B1. Continue from `last-raw`**: 6 000 more steps at lr 3e-5 cosine, K = 8, no EMA | The plateau sits at a decayed lr; more pairs per step and a fresh schedule usually give another 20–40 %. That probably still does not reach 2.0 mrad. | ≈ 2.5 h |
| **B2. 5-step student** (`--student-steps 5`) | Much smaller gap: 3.5 mrad undistilled. It should fall below the compile noise floor (≈ 1.5 mrad). b1 ≈ 9.8 + 5 × 0.69 ≈ 13.3 ms vs 16.7 (−3.4 ms). It is then the teacher for a 5 → 1 stage. | ≈ 2 h |
| B3. lr 1e-4 + `--chunk-early-weight 2` on the first 10 positions | Targets the executed part of the chunk. It trades error on the chunk tail for error on the first actions. | ≈ 2 h |
| B4. Closed-loop check of run A anyway | Measures how strict the 2.0 mrad gate really is. A 5-step-like map predicts −5 pp. | ≈ 20 min per arm |

Recommendation: **B2 first, then B1.**
- B2 is the most likely to give a deployable, gate-passing student. Its saving is smaller (−3.4 ms), but real.
- B1 tests whether S = 2 can reach the gate at all.
- Both need the GPU to themselves, so they run after the eval-defaults baseline window.

## 11. Run B2 result (S = 5, 2026-12-11 00:07–03:40 UTC): Tier 0 passed

The user chose B2 first. Configuration: §4 defaults, except `--student-steps 5 --steps 4000 --lr 3e-5 --ema-decay 0` and `--micro-batch 32`.

- The first launch with `--micro-batch 64` peaked at 40.9 GiB, above the 32 GB card. It spilled into shared memory and was aborted (`s5_run1_oom_aborted`). A 5-step student keeps activations for 10 expert passes per pair, against 4 for S = 2.
- At micro-batch 32: 3.17 s/step, peak 22.2 GiB, 3 h 31 min in total.
- Time split: student 8 328 s, teacher 3 294 s, prefix 851 s, data 113 s.

Data: `F:/armigo/scratch/step-distill-2026-12-10/s5_run1` (`last` = raw weights, `step-00{1,2,3}000`).

Held-out 128 pairs (half DSRL latents), student 5 steps vs teacher 10 steps, in mrad:

| Step | mean \|Δa\| | DSRL half | first-action max | first-10 max | chunk max |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (undistilled P1 at 5 steps; failed closed loop) | 3.54 | 3.50 | 6.17 | – | 16.0 |
| 500 | 2.63 | 2.55 | 6.26 | – | 13.0 |
| 1 000 | 2.65 | 2.63 | 4.85 | – | 12.8 |
| 1 500 | 1.91 | 1.87 | 4.00 | – | 9.2 |
| 2 000 | 1.78 | 1.74 | 3.51 | – | 8.5 |
| 3 000 | 1.50 | 1.47 | 3.01 | – | 7.3 |
| **4 000 (`last`)** | **1.46** (p95 1.78) | **1.43** | **2.86** | 4.84 | **6.9** |
| reference: compile vs eager (passed closed loop) | 1.5 | – | – | – | 23 (max over 200 inputs) |

- **Tier 0 passed.** 1.46 mrad ≤ 2.0 overall and 1.43 ≤ 2.5 on the DSRL half.
  - The student's map is as close to Φ₁₀ as `torch.compile`'s rounding is to eager.
  - Its errors are 2.4× smaller than the undistilled 5-step map's on every metric (mean, first action, chunk max).
  - The curve was still slowly falling at the end (1.50 → 1.47 → 1.46).
- **The DSRL half is fitted as well as the plain half** throughout. The DSRL transfer test (S5 + unchanged actor) can therefore go straight to closed loop.
- The weights moved 0.73 % from P1 (run A: 2.3 %).
- **Expected latency** at b1 with graph + compile + hoist/fuse: 9.8 + 5 × 0.69 ≈ **13.3 ms vs 16.7 ms** (−3.4 ms, −20 %). With the graph alone: 23.5 ms, as measured for 5 steps in L2, vs 34.3 ms.

### Next: Tier 1 closed loop (not started)

Arms on dev400c salt 0, graph server, `--num-steps` not passed (the checkpoint default is 5):

| Arm | Policy | Control |
| --- | --- | --- |
| S5 | `s5_run1/last` | P1 10 steps |
| S5 + DSRL | `s5_run1/last` + `actor_run2_final.npz` det, unchanged | P1 + DSRL det 10 steps |

- **Controls must come from the same renderer.** eval-defaults rebuilt the baselines on 5090 rendering on 2026-12-11 (`b5090_*`), so the 12-09 numbers (331 / 372) are not valid controls if the protocol changed. Pair against the new baselines run under the same settings.
- Cost: about 20 min per arm with the GPU to itself, so 40 min in total.
- If S5 passes, the same recipe with the S5 student as teacher (`--teacher-ckpt s5_run1/last --teacher-steps 5`) gives the 5 → 1 stage.

## 12. Tier 1 closed loop of S5 (2026-12-11 10:39–10:57 UTC, exclusive GPU)

Setup:
- Harness and defaults are those of the 5090-render baselines: `F:/armigo/scratch/baseline-5090-2026-12-10/run.sh`, from the eval-defaults worktree.
  - dev400c salt 0, EMA 0.35, stop-commit K = 15.
  - Batched server: pad8 × 12, `--cuda-graph`, warm calibration cache.
  - All workers rendered on the RTX 5090.
- Only `--ckpt` changed, to `s5_run1/last`. The server reported `num_steps: 5`.
- Script: `F:/armigo/scratch/step-distill-2026-12-10/run_cl_s5.sh`.
- Comparison: `cl_compare.py` → `closed_loop/compare.json`. Paired dual success, exact McNemar, Newcombe 95 % CI.

| Arm | dual / 400 | vs control | A only : B only | Δ (pp) | 95 % CI (pp) | McNemar p |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| **S5 + DSRL det** (actor unchanged) | **372** | DSRL det 10-step (373) | 2 : 3 | −0.25 | [−1.72, +1.18] | 1.00 |
| S5 | 323 | P1_r1 (333) | 12 : 22 | −2.5 | [−5.46, +0.41] | 0.12 |
| S5 | 323 | P1_r2 (339) | 10 : 26 | −4.0 | [−7.05, −1.04] | 0.011 |
| noise floor: P1_r1 | 333 | P1_r2 (339) | 9 : 15 | −1.5 | [−4.04, +0.99] | 0.31 |

- **The DSRL transfer works.** The noise-space actor trained on P1's 10-step map, used unchanged on the 5-step student, gives 372 vs 373.
  - The CI lower bound is −1.7 pp, inside the −2 pp margin. This arm passes Tier 1.
  - Failure modes are the same as the control's: timeout 25 vs 27, outside_plate 4 vs 5.
  - This is the arm that matters for deployment: P1 + DSRL is the best policy, at 92.75 % on confirm400.
- **The bare student (S5 without DSRL) does not pass.** It loses 2.5–4.0 pp against two P1 runs.
  - Extra failures are spread: height_out_of_range 22 vs 16, timeout 48 vs 41–47, brick_lost 6 vs 4.
  - Of the 324 layouts P1 solved in both runs, S5 fails 17.
  - The undistilled 5-step map lost about 5 pp (311 vs 331, iGPU render). Distillation recovers roughly half of that.
  - A plausible reading: the DSRL actor steers the noise into a region where the student's map is accurate and the outcome is robust, while plain N(0, I) noise still exposes the residual 1.5 mrad error at borderline layouts. This has not been tested.
- **The −2 pp margin is too tight for a single n = 400 run.** P1 vs itself already has a CI lower bound of −4.0 pp. Treat the bare-S5 numbers as "probably −2 to −3 pp", not as a precise estimate.
- Latency seen by the workers (batched graph server, mean per call): 94–96 ms vs 104–108 ms for the 10-step arms. Wall 523–554 s vs 549–556 s, because the run is bound by calibration and rendering.

### Decision points
1. **Tier 2 for S5 + DSRL.** confirm400 salts 0/1/3 against the 92.75 % DSRL reference.
   - About 30 min of exclusive GPU.
   - Pair it against a fresh 5090-render DSRL run, because the old reference was rendered on the iGPU.
2. If the bare policy matters too, close the gap:
   - B1-style continuation of S5 at lower lr; the curve was still falling at 4 000 steps;
   - or reweight the final loss toward plain noise;
   - or train the 5 → 1 stage only after this is settled.

## 13. Tier 2: confirm400 of S5 + DSRL (2026-12-11 11:00–11:53 UTC, exclusive GPU): passed

Acceptance standard (user-approved 2026-12-11, `docs/vla/SMOLVLA_LATENCY_ACCEPTANCE_2026-12-11.md` on `claude/nice-tesla-eedce1`):
- The gate is the deployed configuration, P1 + DSRL det.
- A model with changed weights must pass dev400c **and** confirm400 salts 0/1/3, pooled and paired, with the 95 % CI lower bound ≥ −2 pp.

Setup:
- Script: `F:/armigo/scratch/step-distill-2026-12-10/run_confirm_s5.sh`.
- Harness as in §12, plus `--starts-root confirm400 --noise-seed-salt {0,1,3}`.
- Control: a fresh 5090-render DSRL det run on 10-step P1, interleaved per salt. The 12-06 runs used the iGPU renderer and an eager server.
- All 6 runs rendered on the RTX 5090.

Stats from `python scripts/vla/sort_paired_compare.py …` → `confirm400/compare.json`:

| Salt | S5 + DSRL | DSRL (5090) | A only : B only | Newcombe 95 % CI (pp) | McNemar p |
| --- | ---: | ---: | ---: | --- | ---: |
| 0 | 373 | 373 | 3 : 3 | [−1.53, +1.53] | 1.00 |
| 1 | 374 | 373 | 3 : 2 | [−1.18, +1.72] | 1.00 |
| 3 | 370 | 375 | 1 : 6 | [−2.94, +0.25] | 0.125 |
| **pooled (1200)** | **1117 (93.08 %)** | **1121 (93.42 %)** | **7 : 11** | **[−1.11, +0.42]**; layout bootstrap [−1.17, +0.50] | 0.48 |

- **Passed.** The difference is −0.33 pp, and both lower bounds are above −2 pp.
  - Against the 12-06 iGPU reference (1113, 92.75 %), S5 + DSRL is +0.33 pp, CI [−0.38, +1.07].
  - The fresh DSRL control vs the 12-06 iGPU run is +0.67 pp, p = 0.10. The renderer and harness change did not shift the DSRL rate.
- Salt 3 alone (−5 layouts) is the weakest part, but it is within salt-to-salt noise. Pooling over salts was the pre-registered test.
- Together with §12, the step-distilled expert can replace P1's expert under DSRL. Nothing is retrained: the VLM, the end head and the DSRL actor are unchanged.
- **Latency at batch 1, from the §6 table (not re-measured on the S5 checkpoint).** With graph + compile + hoist/fuse: about 13.3 ms vs 16.7 ms. With the graph alone: about 23.5 ms vs 34.3 ms.
  - The parent session is measuring fused + S5 + DSRL as a stack.

### Open
- The bare S5 loses 2.5–4 pp (§12). It matters only if the bare policy is ever deployed without DSRL.
- 5 → 1 or 2 steps would need either a second distillation stage with S5 as teacher, or a fix for the S = 2 objective (§10). It would save at most another 2.8 ms at b1.
