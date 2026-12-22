# Rerunning the published experiments

This page lists the seeds behind the published numbers and the commands that rerun the three rounds of the improvement loop. Raw per-episode data is not published, so you can run the experiments again, but you cannot recompute the original tables from the original logs.

| Result | Seeds | Rerun with public files |
|---|---|---|
| Three rounds of the improvement loop | public | yes, see below |
| ACT grasp, 383/400 and 386/400 | public, with a per-layout table in `results/act_grasp_*` | yes, see "The ACT grasp" |
| SmolVLA sort, 92.75 % | public, `config/seeds/smolvla_sort.json` | the policy runs (README, "Run the learned policies"), but this test starts from saved states with the brick held, and those are not published |
| Full system, 784/800 (stricter criterion, see below) | public, suite `e2e_sort_800` | yes: `run_arms.py` with `--suite e2e_sort_800` and `--arms A` (script) or `--arms B` (SmolVLA), see README |
| Brick detector | public generator arguments | data can be rendered again; training was not repeated from this page |

## Seeds

- `config/seeds/manifest.csv` has one row per seed set of the experiments above: its role (training, development, sealed, ...), the layout seeds, the camera conditions and the file that defines it.
- `config/seeds/smolvla_sort.json` holds the exact seed lists of the SmolVLA sets. Their seeds are not consecutive, because layouts without a usable grasp were left out.

Within each study no training layout is used for evaluation; `tests/repo/test_seed_manifest.py` checks this. Seeds of the sealed sets are public now, so a future sealed test needs new ones.

## The three rounds

Each round compares the code before a fix (control) with the code after it (candidate) on 96 new layouts, each with a defective and a clean brick. An episode counts as a success when the brick ends in the correct bowl. The stricter engineering criterion (no stall, slip or collision) is not part of these numbers.

| Round | Fix | Control | Candidate | Camera conditions | Published successes |
|---|---|---|---|---|---|
| 1 | find dim, white, black and arm-adjacent bowls | `9915d4f` | `67bc187` | fixed, recal, drift | 436 → 556 of 576 |
| 2b | read the brick from a view the arm does not hide | `67bc187` | `a5baa1e` | fixed, recal, drift | 542 → 563 of 576 |
| 3 | recalibrate when the wrist-ring check is rejected | `53e03c4` | `6f40f8d` | drift | 187 → 188 of 192 |

`fixed` uses the nominal cameras, `recal` moves the cameras and calibrates them, `drift` moves them after calibration. Round 2b is the accepted second version of round 2. The first version (`7e16fe8`, layouts 4100301-4100396) was rejected and has no command here.

### Setup

Follow "Install" and "Run the inspection agent" in the [README](../README.md): install the project, download the detector to `models/detector` and create the detector's Python environment. The script needs the full Git history, so do not use a shallow clone.

### Commands

Start with a quick check of two episodes per arm. It takes a few minutes:

```bash
uv run --no-sync python scripts/experiments/rerun_round.py --round 3 --detector models/detector/sup-v7bot.json --out results/my_check --workers 2 --case-limit 2
```

Then run a full round:

```bash
uv run --no-sync python scripts/experiments/rerun_round.py --round 1 --detector models/detector/sup-v7bot.json --out results/my_round1 --workers 4
```

```bash
uv run --no-sync python scripts/experiments/rerun_round.py --round 2b --detector models/detector/sup-v7bot.json --out results/my_round2b --workers 4
```

```bash
uv run --no-sync python scripts/experiments/rerun_round.py --round 3 --detector models/detector/sup-v7bot.json --out results/my_round3 --workers 4
```

The script checks out both commits below `--out`, runs them on the same cases and prints the paired comparison. `n01` counts the episodes the fix repaired, `n10` the ones it broke. The result is also written to `<out>/round-<round>-<suite>.json`. If a run stops, the same command continues it.

Round 3 has 384 episodes. With `--workers 14` on an RTX 5090 it took 30 minutes and 11 GB of disk space. Rounds 1 and 2b have 1152 episodes each, so expect three times as much. Every worker opens its own rendering context and loads the detector; more than 16 at once made the graphics driver fail here.

To check for regressions on older layouts, add `--suite`: `round_00_clutter_60` for every round, `round_01_fresh_192` for rounds 2b and 3, `round_02b_fresh_192` for round 3. The failure cases each fix had to repair are listed under `bank_ids` in `config/agent_bench/failure_bank/`.

### Why your numbers can differ

- **Brick meshes.** The original runs used other brick meshes that cannot be redistributed. The script uses the generated meshes of this repository. Their shape is slightly different, so a borderline grasp or drop can end differently.
- **Graphics card.** Renderings differ slightly between graphics cards and drivers, and this can change single episodes.
- **Operating system.** The published runs are from Windows. On Linux the last digits of the physics differ, and in contact this grows into different trajectories.
- **Two settings.** The old code holds a fixed path to the detector's Python and does not know the later suites. `scripts/experiments/rerun_round_arm.py` sets both when it starts; everything else is the code of the listed commit.

### What a rerun gave

On 2026-12-22 the commands were run from a fresh clone of the public repository. Rounds 1 and 2b were run in part, with `--case-limit 40` (120 of 576 pairs).

| Round | Pairs | Original, same cases | Rerun | Episodes with a different result |
|---|---|---|---|---|
| 1 | 120 of 576 | 90 → 120 | 90 → 117 | 3 of 240 |
| 2b | 120 of 576 | 110 → 120 | 111 → 119 | 2 of 240 |
| 3 | 192 of 192 | 187 → 188 | 187 → 188 | 0 of 384 |

All five differences are under `drift`. The three of round 1 come from the brick meshes: with the original meshes, all 40 drift cases of that arm gave the original result again. The cause of the two in round 2b was not checked. The full rounds 1 and 2b were not repeated, so their totals can differ from the published ones by more than these few episodes.

## The ACT grasp

Set up the policies as in the [README](../README.md). This command repeats the static part of the sealed test, 400 layouts with the script and with ACT (published: 394 and 386 first grasps):

```bash
uv run --no-sync python scripts/vla/final_m3.py --seeds final --confirm-final --conditions static --engine mujoco --ckpt models/act --workers 8 --out results/my_act_final
```

The published result per layout is in `results/act_grasp_speedacc_2026-11-29/final/mujoco/per_layout.csv`. On 2026-12-22 the command was tried from a fresh clone on 8 development layouts (`--seeds rl-dev:8` instead of `--seeds final --confirm-final`), where both grasped all 8; the full test was not repeated.

## Detector data

The detector's layouts and their training and test split follow from the generator arguments. The published model was trained on the first three sets; the fourth set gave its thresholds.

```bash
uv run --no-sync python scripts/anomaly/render_dataset.py --task cross_var --n 400 --seed 2031 --k 12 --image-size 256 --out results/my_detector/v4
```

```bash
uv run --no-sync python scripts/anomaly/render_dataset.py --task cross_var --n 400 --seed 2031 --k 12 --image-size 256 --only-defective-train --out results/my_detector/v5def
```

```bash
uv run --no-sync python scripts/anomaly/render_bottom.py --n 300 --seed 7001 --seed-start 800001 --out results/my_detector/v7bot
```

```bash
uv run --no-sync python scripts/anomaly/render_dataset.py --task cross_var --n 600 --seed 4049 --k 12 --image-size 256 --out results/my_detector/v6
```

The layouts and the split were compared with the original data and are identical. The commands themselves were tried on two or three layouts each.
