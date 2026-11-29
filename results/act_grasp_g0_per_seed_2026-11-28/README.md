# G0 per-seed table: script vs B vs GRPO r1 / r2 (2026-11-28)

Checks the numbers in `docs/vla/ACT_GRASP_ROUND_SUMMARY_2026-11-28.md` seed by seed. Built with the functions in
`scripts/vla/eval_g0_protocol.py` (`load_arm`, `paired_table`) from the existing eval_act_grasp outputs; nothing re-run.

Protocol of every run: v3 cases, `drift` cameras, oracle bowls, `--localise vote --drift-alarm`, perceived prior;
ACT arms `--replan-interval 50 --precision fp32`. Seeds: set 1 = 5100001–5100200 (G0), set 2 = 7100001–7100200
(GRPO det-eval range; also used to pick checkpoints).

| arm | set 1 source | set 2 source |
|---|---|---|
| script | `C:/scratch/reverse-act/g0-200/scripted-vote-alarm` | `F:/scratch/grpo/g0h-200-fp32/scripted-vote-alarm` |
| B | `F:/scratch/grpo/g0-200-fp32/act-clean-lr1e-4-best-vote-alarm-r50-fp32` | `F:/scratch/grpo/g0h-200-fp32/act-clean-lr1e-4-best-…` |
| r1 it60 | `F:/scratch/grpo/g0-200-fp32/act-r1-iter-0060-…` | `F:/scratch/grpo/g0h-200-fp32/act-r1-iter-0060-…` |
| r2 it40 | `F:/scratch/grpo/g0-200-fp32/act-r2-iter-0040-…` | `F:/scratch/grpo/g0h-200-fp32/act-r2-iter-0040-…` |

The scripted runs are `scripted-vote-alarm`: **no `descend_close_ratio` 1.3 override** (default None). The summary's
"close 1.3" label for the 395 baseline is wrong; the 395 is the default scripted planner.

Files: `per_seed.csv` / `per_seed.json` (400 rows: `<arm>_lifted`, `<arm>_failure`), `paired_vs_{script,B,r1_it60}.json`
(wins, losses, exact McNemar p, and the seed lists).

## Totals (all match the summary)

| arm | set 1 | set 2 | 400 | no_clamp / BRICK_LOST / BRICK_NOT_FOUND |
|---|---|---|---|---|
| script | 197 | 198 | **395** | 0 / 2 / 3 |
| r1 it60 | 192 | 191 | **383** | 7 / 7 / 3 |
| r2 it40 | 192 | 187 | **379** | 12 / 6 / 3 |
| B | 183 | 182 | **365** | 23 / 9 / 3 |

Paired (wins:losses, exact McNemar): script vs r1 **12:0** (p = 0.0005); B → r1 **22:4** (p = 0.0005);
B → r2 16:2 (p = 0.0013); r1 vs r2 9:5 for r1 (p = 0.42). All as in the summary.

## The "GRPO also failed 2 of the 3 script failures" contradiction

The 12:0 is right. On set 1 the script failed 3 seeds, and **r1 iter-60 failed all 3**, as did every other
checkpoint evaluated on set 1 (train-02, DAgger r1, B in bf16 and fp32, r1 iter-20/30/60 in bf16 and fp32, r2
iter-20/40): no ACT checkpoint lifted a seed the script missed, on either set.

| seed | script | B, r1, r2 (all checkpoints) |
|---|---|---|
| 5100020 | BRICK_NOT_FOUND | BRICK_NOT_FOUND |
| 5100099 | BRICK_LOST | no_clamp |
| 5100132 | BRICK_NOT_FOUND | BRICK_NOT_FOUND |

The likely source of the "2" is that 2 of the 3 are BRICK_NOT_FOUND: perception fails before the grasp, so every
arm fails them identically. Only one (5100099) is a grasp failure, and the ACT fails it too.

## What r1 still loses

- r1's 17 failures break down as 3 BRICK_NOT_FOUND shared by all arms, 2 on seeds the script also fails (5100099,
  7100086), and **12 on seeds the script lifts**:
  - BRICK_LOST ×7: 5100008 5100197 7100042 7100045 7100058 7100164 7100197
  - no_clamp ×5: 5100051 5100057 5100193 7100003 7100032
- On 7 seeds the script lifts, B, r1 and r2 all fail. These are the natural oversampling targets for r3.
- The 3 BRICK_NOT_FOUND seeds (5100020, 5100132, 7100111) fail in every arm, so no arm can score above 397/400. Grasp training cannot fix them.

## Every seed where some arm failed (41 of 400)

| seed | script | B | r1 it60 | r2 it40 |
|---|---|---|---|---|
| 5100008 | ok | BRICK_LOST | BRICK_LOST | BRICK_LOST |
| 5100011 | ok | no_clamp | ok | ok |
| 5100020 | BRICK_NOT_FOUND | BRICK_NOT_FOUND | BRICK_NOT_FOUND | BRICK_NOT_FOUND |
| 5100048 | ok | no_clamp | ok | ok |
| 5100051 | ok | ok | no_clamp | ok |
| 5100057 | ok | no_clamp | no_clamp | no_clamp |
| 5100068 | ok | no_clamp | ok | no_clamp |
| 5100074 | ok | BRICK_LOST | ok | ok |
| 5100099 | BRICK_LOST | no_clamp | no_clamp | no_clamp |
| 5100117 | ok | no_clamp | ok | ok |
| 5100123 | ok | no_clamp | ok | ok |
| 5100129 | ok | no_clamp | ok | no_clamp |
| 5100132 | BRICK_NOT_FOUND | BRICK_NOT_FOUND | BRICK_NOT_FOUND | BRICK_NOT_FOUND |
| 5100138 | ok | no_clamp | ok | ok |
| 5100163 | ok | no_clamp | ok | ok |
| 5100168 | ok | no_clamp | ok | ok |
| 5100193 | ok | no_clamp | no_clamp | ok |
| 5100197 | ok | ok | BRICK_LOST | ok |
| 5100199 | ok | no_clamp | ok | no_clamp |
| 7100003 | ok | ok | no_clamp | ok |
| 7100031 | ok | no_clamp | ok | ok |
| 7100032 | ok | no_clamp | no_clamp | no_clamp |
| 7100036 | ok | no_clamp | ok | no_clamp |
| 7100042 | ok | ok | BRICK_LOST | ok |
| 7100045 | ok | BRICK_LOST | BRICK_LOST | BRICK_LOST |
| 7100058 | ok | BRICK_LOST | BRICK_LOST | BRICK_LOST |
| 7100066 | ok | ok | ok | no_clamp |
| 7100072 | ok | no_clamp | ok | ok |
| 7100082 | ok | BRICK_LOST | ok | no_clamp |
| 7100086 | BRICK_LOST | no_clamp | no_clamp | BRICK_LOST |
| 7100091 | ok | BRICK_LOST | ok | ok |
| 7100111 | BRICK_NOT_FOUND | BRICK_NOT_FOUND | BRICK_NOT_FOUND | BRICK_NOT_FOUND |
| 7100121 | ok | no_clamp | ok | ok |
| 7100128 | ok | no_clamp | ok | ok |
| 7100144 | ok | no_clamp | ok | no_clamp |
| 7100146 | ok | BRICK_LOST | ok | no_clamp |
| 7100164 | ok | BRICK_LOST | BRICK_LOST | BRICK_LOST |
| 7100166 | ok | ok | ok | no_clamp |
| 7100180 | ok | no_clamp | ok | ok |
| 7100197 | ok | BRICK_LOST | BRICK_LOST | BRICK_LOST |
| 7100198 | ok | no_clamp | ok | ok |
