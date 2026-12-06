# SmolVLA sort DSRL result, 2026-12-06

Plan: `SMOLVLA_SORT_DSRL_PLAN_2026-12-05.md`. Data: `F:/scratch/smolvla-sort-2026-12-02/dsrl`. Code: fe98e68.

## Result

The DSRL actor, run deterministically on top of frozen P1, lifts confirm400 dual success from **82.2 % to 92.75 %**:
+10.6 pp, layout-bootstrap 95 % CI [8.25, 13.1], with 133 layout×salt pairs gained and 6 lost.
This passes the 85 % engineering gate.

| confirm400, salts 0/1/3 pooled (1200 layouts, 2400 branches) | P1 (commit15) | DSRL det |
|---|---|---|
| dual success | 986 (82.2 %) | 1113 (92.75 %) |
| branch success | 2141 | 2280 |
| wrong plate READY | 16 | 2 |
| timeout | 165 | 104 |
| READY rejected | 77 | 14 |
| brick lost | 1 | 0 |

Per salt, dual success for P1 / DSRL is 323 / 372, 331 / 373 and 332 / 368.

dev400c salt 0 (selection set, one salt):

| arm | dual success |
|---|---|
| P1 | 331 |
| DSRL sample mode | 347 |
| DSRL det | 371 (+10.0 pp [6.5, 13.5], 47 / 7) |
| zero-latent det control | 324 |

The control rules out "the first 6 noise dims ≈ 0" as the cause: DSRL det beats the control by +11.75 pp [8.5, 15.25], 51 / 4.

## What was run

- **Smoke test.** P1 on 64 narrow layouts with 5 noise salts. Mean branch success 37.7 %, best-of-5 57.0 %.
- **run1.** Plain SAC diverged: an entropy bonus on a 300-dim latent pays about α·|H| per step, and Q climbed to 6e6.
  The actor saturated tanh, and dual success fell from 66/96 to 0.
- **run2.** The entropy bonus was replaced by −β·KL(π ‖ prior) with β 0.01. The prior is the round-0 actor, 1.5·tanh(N(0,1)).
  Other settings: Q targets clipped to [−1, 1], LayerNorm in the critic, lr 1e-4, 1000 updates per round, 96 training layouts per round,
  61 rounds in about 7.3 h. Training-set dual success went from 61.7 % (rounds 0–4) to 70.8 % (rounds 50–60) in sample mode.
  The policy stayed close to the prior: KL about 0.5, mean |μ| 0.04.
- **Final actor.** `dsrl/eval_dev400c/actor_run2_final.npz`.
  Inference is P1 + EMA 0.35 + stop-commit K=15, with `--latent-actor <npz> --latent-mode det`.
  The first replan uses seeded noise; every later replan sets noise dims 0–5 to 1.5·tanh(μ(prev pooled prefix, proprio)).

## Caveats

- Det mode was chosen on dev400c (det against sample). confirm400 was run once per salt with no further selection.
- Everything was measured in MuJoCo with the batched pad-to-max server. The actor reads the VLM pooled prefix, so a real-camera domain shift moves its inputs as well.
