# M0: baseline, public executor, scripted speed variants (G0 5100001–5100200, MuJoCo)

2026-11-29, branch `claude/project-thread-8sx69j` (code at c0a6d90). Hand-off criterion `handoff-v1`
(`src/digital_twin_armigo/agent/handoff.py`): from the first frame of the grasp segment to the first frame after which
the gripper frame has been at least 48 mm high, the arm joints still (< 0.10 rad/s) and the deployable grip evidence
(gripper held ≥ 0.05 rad above its command, realistic contact estimate) on for 10 consecutive frames; success also
needs `held_truth` at that frame (brick +30 mm, both true jaw forces > 0.02 N). Budget 300 frames. The legacy
`lifted` field is unchanged and reported next to it.

## Commands

```
bash F:/scratch/speedacc/run_m0_g0.sh            # 5 arm runs, 8 + 8 workers, logs + start/end times in m0_g0_200/logs
python scripts/vla/analyze_speedacc_m0.py --out results/act_grasp_speedacc_2026-11-29/m0 \
  script=.../scripted/scripted-vote-alarm r1_legacy=.../r1-legacy/act-r1-iter-0060-vote-alarm-r50-fp32 \
  r1_public=.../r1-public/act-r1-iter-0060-vote-alarm-r50-fp32-pub \
  script_as085=.../scripted-as085/scripted-as0.85-vote-alarm script_as080=.../scripted-as080/scripted-as0.8-vote-alarm \
  --history script=C:/scratch/reverse-act/g0-200/scripted-vote-alarm \
  --history r1_legacy=F:/scratch/grpo/g0-200-fp32/act-r1-iter-0060-vote-alarm-r50-fp32
```

Common flags: `--split train --cameras drift --localise vote --drift-alarm --replan-interval 50 --prior-source
perceived --precision fp32`. r1 = `F:/scratch/grpo/r1/iter-0060` (model.safetensors sha256 `fc09cb59…6c6f`).
Raw rollouts: `F:/scratch/speedacc/m0_g0_200/<run>/<arm>/case-<seed>/`.

The scripted arm's legacy and public executors are the same code path (the scripted grasp already lifts after 4
clamp frames; both get the same post-lift verify hold), so one scripted run stands for both.

## Reproduction

- 12-seed rerun and the 200-seed scripted run are bit-identical to the 2026-11-28 runs (lifted and frame count, 200/200).
- r1 legacy: 192/200 again; 197/200 seeds identical, 3 differ (5100008, 5100145, 5100193): known fp32 CUDA / render
  noise (memory note act-run-nondeterminism-cause).
- Step-MCP `act_grasp` now runs the vote localisation + drift alarm and replans every 50 frames, as the evaluation
  does. `scripts/vla/check_step_mcp_parity.py` on 5100001 and 5100003: identical up to the grasp start (pose, prior,
  roll, segments), grasp actions within 3e-4 rad, same segment lengths and outcome.

## Results (n = 200)

| arm | legacy lifted | stable hand-off | median (frames) | P95 | ≤150 frames (5 s), all layouts | vs script |
|---|---:|---:|---:|---:|---:|---|
| script (1.0) | 197 | 197 | 135 | 146 | 98.5 % | — |
| script approach 0.85× | 197 | 197 | 128 | 139 | 98.5 % | 0∶0, paired median −7 |
| script approach 0.80× | 197 | 197 | **125** | 136 | 98.5 % | 0∶0, paired median −10 |
| r1, legacy executor | 192 | 192 | 146 | 189 | 67.0 % | 0∶5, paired median +10, ratio 1.07 |
| r1, public executor | 192 | 192 | 145 | 182 | 77.5 % | 0∶5, paired median +8, ratio 1.06 |

Phase medians of successes (frames): script approach 67 / pre-close wait 11 / close→grip 11 / lift 42 / verify 6;
r1 public 78 / 13 / 13 / 41 / 0. So r1's extra time is in the approach (+11) and the near-contact settling (+4), not
in the waiting after the clamp: the public executor removes only the end-head wait (r1 legacy grip→lift 2 frames and a
lift that runs past the stable window), which moves the median by 1 frame and the P95 by 7.

r1 losses vs script (same 5 seeds under both executors): 5100008 (grip evidence without true jaw contact, brick lost
in the lift: a false deployable grip), 5100051 / 5100057 (no clamp, centring 17 / 40 mm off), 5100193 (18 mm off,
dropped), 5100197 (centred, dropped in the lift). Script failures: 2 × BRICK_NOT_FOUND, 1 × BRICK_LOST (shared).

## Gate 0

0.80× script: 197/200 ≥ 196 ✓, median 125 > 115 ✗. The free-space approach is the only thing the plan lets the
static script shorten; the 42-frame lift and the 10-frame stable window are fixed, so 115 is out of reach. r1 is
behind on both axes (5 fewer successes, +8 frames, P95 +46). Per the plan's exception, the static speed race ends
here: **no static time-reward training**. The fastest qualified open-loop script for M2a is the 0.80× variant.
