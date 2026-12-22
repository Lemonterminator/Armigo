# Repository architecture

Directory map and layering rules for the Armigo digital twin. This file is the living spec: when a folder is added
or a rule changes, update it here, and keep `tests/repo/test_repo_invariants.py` checking the rules that can be
checked mechanically.

First written 2026-12-09 for the layout restructure on branch `claude/restructure-layout` (scope B: move files and
rewrite imports; package internals and the `agent`/`vla` coupling stay as they are).

## Top-level folders

| Folder | Holds | Tracked |
|---|---|---|
| `src/digital_twin_armigo/` | the library: every reusable module | yes |
| `scripts/` | command-line entry points, grouped by area; no reusable logic | yes |
| `tests/` | pytest suite, mirroring the `src` package layout | yes |
| `config/` | suites, sim and VLA configs read by scripts and tests | yes |
| `assets/` | MJCF models, meshes, textures | yes |
| `results/` | compact experiment records: summaries, reports, and the exact run scripts of that experiment | partly (see `.gitignore`) |
| `docs/` | this file, experiment write-ups (`docs/vla/`), architecture diagrams | yes |
| `data/`, `mlflow/`, `models/`, `graphify-out/` | local datasets, catalog, MLflow store, downloaded weights and a locally built knowledge graph | no |

`archive/` is removed. Its last contents (`stage3_pose_graph`) stay reachable in git history before this restructure.

## Library packages (`src/digital_twin_armigo/`)

```
digital_twin_armigo/
  __init__.py      only file allowed at the package root
  core/            pure-NumPy foundations shared by both engines
                   constants camera crop depth joints physics sensor_noise presentation metrics benchmarks
                   brick_mesh (generated bricks) paths (packaged files) local_paths (weights, environments and
                   data folders of this machine) filelock
  cli/             the console commands: checks the optional packages, then calls the package's own cli
  inspection/      oracle.py (visibility-constrained defect oracle, planner anti-leakage boundary)
                   scorer.py (numpy-only anomaly scorers)
  mujoco_cell/     MuJoCo sorting cell: scene, cameras, experts, inspection views
  isaac_bridge/    Isaac Lab / PhysX second engine behind a localhost bridge
  runtime/         snapshots, operation ledger, rollout service
  agent/           inspection/grasp agent: perception, policies, twin service and MCP tools
  vla/             student distillation: contract, datasets, servers, DAgger/GRPO/DSRL, LeRobot export
                   (+ lerobot_export.py, lerobot_video.py)
  experiments/     dual-engine experiments, failure ledger, triage
  governance/      bronze -> silver -> gold paired trajectories
  catalog/ inventory/ viewer/   local catalog, data inventory, Rerun/HTML viewers
  tracking/        dataset lineage and MLflow helpers
  perception_nn/   brick segmentation/pose networks
```

### Moves in this restructure

Module file names stay the same unless listed; only the containing package changes.

| Old module | New module |
|---|---|
| `digital_twin_armigo.{constants,camera,crop,depth,joints,physics,sensor_noise,presentation,metrics,benchmarks}` | `digital_twin_armigo.core.<same name>` |
| `digital_twin_armigo.inspection` | `digital_twin_armigo.inspection.oracle` |
| `digital_twin_armigo.inspection_scorer` | `digital_twin_armigo.inspection.scorer` |
| `digital_twin_armigo.lerobot_export` | `digital_twin_armigo.vla.lerobot_export` |
| `digital_twin_armigo.lerobot_batched_video` | `digital_twin_armigo.vla.lerobot_video` |

There are no compatibility shims: the old import paths stop working. Every reference inside the repo is rewritten
(`src`, `scripts`, `tests`, `results` `.py`/`.sh`, Markdown), in absolute (`digital_twin_armigo.camera`) and relative
(`from ..camera`, `from . import camera`) forms. Package `__init__.py` files expose no new re-exports.

### Layering rules

1. `core` imports no other `digital_twin_armigo` subpackage.
2. `inspection` imports only `core`.
3. The package root holds only `__init__.py`.
4. Library code never imports `scripts`. Scripts share code through `src/`; a few scripts in `scripts/vla` still import
   a sibling from the same folder.
5. Every `digital_twin_armigo` import in `src/`, `scripts/` and `tests/` resolves to a module
   (`test_package_imports_resolve`).
6. No files at the `scripts/` root (`test_scripts_root_holds_no_files`).
7. No absolute paths of one machine in `src/` and `scripts/`: use `core/local_paths.py`
   (`test_no_machine_paths`).

Rules 1–3 and 5–7 are tests in `tests/repo/test_repo_invariants.py`. Rule 4 already exists there, minus its `archive`
clause, which goes away with the folder.

### Known import cycles between packages

No modules import each other in a circle when they load. Between packages there are cycles:

- **At load time:** `agent`, `vla` and `governance`. `agent` imports `vla` (`twin_record.py`), `vla` imports `agent` and
  `governance` (`dagger.py`), and `governance` imports `vla` (`gold.py`).
- **Counting imports inside functions as well:** `experiments`, `inventory`, `viewer`, `catalog` and `isaac_bridge` join
  the same cycle.

These packages can therefore not be split into separate distributions as they are. The restructure left this alone; do
not add new imports between them where a function argument or a move to `core` would do.

## Tests (`tests/`)

```
tests/
  conftest.py  fake_score_server.py  repo_paths.py  inventory_helpers.py  viewer_helpers.py  data/      stay at the root
  core/  inspection/  mujoco_cell/  isaac_bridge/  runtime/  agent/  vla/
  experiments/  governance/  catalog/  inventory/  viewer/  tracking/  perception/
  repo/        cross-package checks (test_repo_invariants.py and similar)
```

- A test file goes to the folder of the package it mainly exercises. A test of a script (`scripts/...`) goes to the
  folder of the package that the script mainly drives.
- Test file basenames stay unique across folders, so no `__init__.py` files and no pytest config change are needed.
- `tests` is on pytest's `pythonpath` (`["src", "tests"]`), so the root helpers import by bare name. Running a test
  file directly (`python tests/...`) therefore needs `PYTHONPATH=src;tests` (`src:tests` on POSIX).
- `tests/repo_paths.py` defines `REPO_ROOT`, `TESTS_DIR` and `DATA_DIR`. Tests that located the repo with `Path(__file__).parents[N]` or
  `.parent.parent` use `REPO_ROOT` instead, so later moves do not shift their paths.
- `.github/workflows/ci.yml` lists test files by path; those paths follow the move.

## Scripts (`scripts/`)

Existing subfolders (`vla/`, `anomaly/`, `experiments/`, `isaac/`, `perception/`, `bowl_experiments/`, `sim/`,
`governance/`, `calib/`) stay. The 17 files at the `scripts/` root move (the 18th, `scripts/README.md`, was already deleted):

| Folder | Scripts |
|---|---|
| `scripts/bench/` | `bench_agent.py`, `bench_cross_engine.py`, `bench_physics_expert.py` |
| `scripts/inspection/` | `inspection_visibility.py`, `run_heuristic_inspection.py`, `scan_zone.py`, `scan_zone_report.py`, `top_camera_reach.py`, `relocate_experiment.py` |
| `scripts/gripper/` | `audit_gripper_state.py`, `regress_gripper_state.py` |
| `scripts/media/` | `catalog_record_mujoco.py`, `export_agent_logs.py`, `export_failure_animations.py`, `render_agent_demo.py`, `compare_smoothness_videos.py` |
| `scripts/agent/` | `serve_armigo_qwen.sh` |

After the move no file sits at the `scripts/` root. Moved scripts that derive the repo root from
their own path (`parents[1]`) are adjusted by one level. References to the old script paths in code, configs and
docs are rewritten. The `.gitattributes` rule `*.sh text eol=lf` already covers the moved shell script.

## Results (`results/`)

Code files inside `results/<experiment>/` (44 code files today: 43 `.py`/`.sh` plus 1 `.ps1`) are the exact scripts of that run and stay next to
their outputs; their run scripts use relative paths. They are touched only to rewrite moved imports. New reusable
logic goes to `src/` or `scripts/`, not `results/`.

## Ignore rules

- `data/` is added to `.gitignore` (12 GB of local datasets, junction to `F:/armigo`).
- `results/isaac-bridge/` stays untracked (40 MB of replay scenes); it gets an ignore entry for its `replay/` folders.

## Known side effects

- `mujoco_cell/handeye_rig.py` keys the calibration cache on `pickle.dumps(layout)`. Pickled class paths that move
  change the key, so `ARMIGO_CALIB_CACHE` entries miss once and calibration recomputes. Results are unchanged.
- The catalog's `exporter_code_sha256` hashes a fixed path set; it changed once because `lerobot_export.py` is now
  `vla/lerobot_export.py`, like the hand-eye cache key above. Results are unchanged.
- Checkpoints store `state_dict`s only, so they load unchanged.
- Shell history, notes and MLflow run parameters outside the repo that name old module or script paths will not work
  as written.

## Verification

Each step lands as its own commit (core → inspection → vla → tests → scripts → archive/ignore → docs) and passes:

1. `ruff check src tests` and `ruff format --check src tests` (the CI scope; scripts are covered by step 3).
2. The full `pytest` suite, with the same pass/skip counts as on the base commit.
3. An import audit: `test_package_imports_resolve` checks every `digital_twin_armigo.*` import in `src/`, `scripts/`
   and `tests/` (parsed with `ast`; each module must exist on disk as `src/<dotted path>.py` or
   `src/<dotted path>/__init__.py`, checked by `_module_exists`, nothing is imported), plus a one-off audit of `results/` whose
   unresolved set must not grow against the base commit. This catches missed rewrites in scripts that are too heavy to run.
4. `git grep` finds no remaining old dotted paths (`digital_twin_armigo.camera`, `.inspection_scorer`, ...) and no
   old root script paths.

The knowledge graph (`graphify-out/`) is built locally when needed and is not committed.
