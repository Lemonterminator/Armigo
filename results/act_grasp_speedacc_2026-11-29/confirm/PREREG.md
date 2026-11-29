# Dev confirmation of the M2a frozen-r1 advantages (pre-registered before any run on 9710001–9710200)

Written 2026-11-29 after M2a (commit 809d2ad); code, model, runner and analysis frozen at that commit.

- Layouts: 9710001–9710200 (dev_confirm block, never run before). MuJoCo, same flags as M2a
  (`scripts/vla/m2a_perturb.py --open-scale 0.80 --executor public --wrist-segmenter silhouette`, replan 50).
- Model: r1 `F:/scratch/grpo/r1/iter-0060` (sha256 fc09cb59…6c6f), fp32, live wrist images.
- Arms: `open` (0.80× script), `w2a` (fastest qualified wrist script: w2s is faster but not qualified — 46/60 shift,
  54/60 bias in M2a), `live` (r1). `frozen_approach` in shift only (mechanism check).
- Conditions: static, bias, shift (agent/grasp_perturb.py, unchanged).
- Success: stable hand-off `handoff-v1`; analysis `scripts/vla/analyze_m2a.py` unchanged.

Primary hypothesis (one test): **bias, r1 live vs open, stable hand-off; exact McNemar, two-sided α = 0.05**,
plus the paired difference with a 95 % score interval. Confirmed if p < 0.05 and r1 wins.

Secondary (reported, no promotion on their own):
1. shift, r1 live vs open (McNemar);
2. bias and shift, r1 live vs w2a: paired difference with a 95 % interval (non-inferiority bound −2 points as in the plan)
   and the paired median hand-off-time ratio on common successes (bootstrap by layout);
3. static, r1 live vs open (expected ≤ open; M0/M2a);
4. shift, frozen_approach vs live (M2a: equal → the shift gain is close-phase tolerance, not approach correction).
