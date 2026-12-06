# SmolVLA sort: noise-space RL (DSRL) plan, 2026-12-05

Approved by Linan on 2026-12-05 ("好的，做"). This waives the earlier "no RL before 85 %" gate for this round.
Timebox: one working day of training and eval. If there is no gain, stop.

## Why noise space

- P1 (bc_v3 train512 10k, EMA 0.35, stop-commit K=15) on confirm400 with salts 0/1/3 has a mean dual of 82.2 %.
  Best-of-3 noise per layout gives 90.2 %, and all 3 succeed on only 71.8 %. So about 8 pp of failures depend on the noise draw.
- DAgger, narrow demos and self-imitation all lost because they moved the policy off its demo manifold (slower motion, READY timing).
  Steering the initial flow noise keeps every action a P1 sample. P1's weights stay frozen.
- Reference: Wagenmaker et al., "Steering Your Diffusion Policy with Latent Space RL" (CoRL 2025, arXiv 2506.15799), also on π0.

## Limits

- The end head (READY / stop decision) reads only the pooled VLM prefix, which is independent of the flow noise.
  Noise steers the arm trajectory only. READY timing changes only indirectly, through the states reached.
  If timeouts with the brick settled in the window dominate after RL, add a small learned end-logit offset as a second action (v2).
- The actor sees the previous replan's pooled prefix features, which are 10 frames stale, so no server-side split of `sample_actions` is needed.
  On the first replan it uses standard noise.

## Step 0: smoke test (no training)

- Run P1 on the first 64 layouts of `starts/train_selfimit_narrow` (≤230 mm), salts 0/1/3/4/5, batched server. Data is in `F:/scratch/smolvla-sort-2026-12-02/dsrl/smoke`.
- Read out the mean branch rate against the any-of-5 rate.
- Go if any-of-5 minus the mean is at least 15 pp on narrow layouts. A small gap means the narrow failures are deterministic, and noise steering cannot fix them.

## Method

- **Latent action.** w = b·tanh(μθ(s) + σθ(s)·ε), shape 50 × 6 (horizon × used action dims), b = 1.5.
  The noise dims 6..31 stay standard normal from the seed, as now.
- **Observation s.** The previous pooled prefix (mean + state token, from the server), q_t, q_prev, prev_action, gripper_cmd, segment_frame/500,
  and the target-plate one-hot.
- **Algorithm.** SAC in latent space (DSRL), with twin Q, an auto-tuned temperature, and γ = 0.99 per replan.
  Off-policy, because rollouts cost about 2 s of GPU each and SAC reuses them.
- **Reward (terminal, per branch).** Correct plate READY accepted, no collision: +1 − 0.5·(ready_frame / max_frames).
  Wrong plate: −1. Brick lost or collision: −1. Timeout or READY rejected: 0.
- **Training layouts.** A fresh start block, never used before, with ≤310 mm spacing oversampled (the narrow and mid buckets carry most failures).
  `train_selfimit_narrow` may also be reused, because it is a training block.
- **Infrastructure.** The server accepts an explicit `noise` (50 × 6) and returns `pooled_prefix`. The client runs the actor on CPU,
  logs (s, w, r, s′, done) per replan to npz, and the trainer runs SAC updates between collection rounds.
  The actor runs CPU-side so the shared server stays unchanged apart from these two fields.

## Evaluation

- **Primary.** dev400c salt 0, actor in deterministic mode (w = b·tanh(μ)), paired against P1 on the same batched-server settings.
  Gate: dual success Δ > 0 with paired 95 % CI excluding 0, and wrong-plate count no higher than P1 + 2.
- **If the primary gate passes.** confirm400, salts 0/1/3 against the existing P1 commit15 runs.

## Budget

- About 850 layouts/h (1,700 branches) with the batched server, so roughly 8 h gives about 13k branches and about 370k latent decisions.
- Eval: dev400c takes about 28 min per arm.
