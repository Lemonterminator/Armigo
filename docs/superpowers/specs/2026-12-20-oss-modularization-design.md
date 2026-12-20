# Open-source modularization: design

Date: 2026-12-20. Branch: `claude/oss-modularize`. Status: waiting for review.

## Goal

Someone who has never seen this repository can `pip install` the library, run a sorting episode in MuJoCo from an empty
folder, and import one layer without pulling in the layers above it. Simulation behaviour does not change.

One repository, one distribution (`digital-twin-armigo`, import name `digital_twin_armigo`), optional extras. The layers
below are the lines along which it could later be split into several distributions; that split is not part of this work.

### Out of scope

- Splitting into several distributions or repositories; renaming the import package.
- New features, retraining, new evaluation runs.
- Moving or rewriting experiment records in `results/` beyond imports and paths that would otherwise break.
- Uploading model weights to Hugging Face and the package to PyPI (see "Decisions").

## Where it stands (measured on `2ddf762`)

| Problem | Evidence |
|---|---|
| The wheel does not work on its own | Built and loaded outside the repo: 4 HTML files are the only data; `ASSETS_DIR` points to a folder that does not exist. 15 modules locate the repo with `parents[3]`. |
| Import cycles | `agent`↔`vla`, `agent`↔`experiments`, `agent`↔`inventory`, `vla`↔`governance`; `isaac_bridge` also imports `agent.twin_mujoco`, and `agent` imports `viewer.live`. |
| Machine paths | Drive-letter paths in 10 files of `src`, 82 of `scripts`, 18 of `tests`, 6 of `config` (some are only comments). |
| The library starts scripts by repo path | `inspection.scorer`, `isaac_bridge.client`, `vla.sort_carry`, `catalog.jobs`. |
| The simulator writes into the asset folder | `Cell` writes `_marker_*.png`, `_calib_card.png` and `_sorting_cell_<pid>.xml` next to `so101.xml`. An installed package may be read-only. |
| Very large modules | `agent/twin_mujoco.py` 3418 lines (one class with 88 methods), `vla/sort_carry.py` 2198, `vla/dagger.py` 1681. |
| No release files | No LICENSE, asset credits, contribution guide or example. |

Test baseline before step 1: 1432 passed, 32 skipped, 1 xfailed (RTX 5090 renderer).

## 1. Layers

A package may import only packages **above it in this table**. This holds for lazy imports inside functions too.

| # | Package | Holds | Group |
|---|---|---|---|
| 1 | `assets` (new) | packaged models and scene configs, and the functions that locate them | foundation |
| 2 | `core` | NumPy foundations, plus `settings`, `contract`, `splits`, `eval_seeds`, `taxonomy` | foundation |
| 3 | `inspection` | defect oracle, scorer clients | foundation |
| 4 | `runtime` | snapshots, operation ledger, canonical hashing | foundation |
| 5 | `tracking` | lineage, MLflow helpers | foundation |
| 6 | `mujoco_cell` | MuJoCo sorting cell | simulation |
| 7 | `policy_io` (new) | what a policy sees and returns: contract, wire format, client, server base, LeRobot export | simulation |
| 8 | `catalog` | episode catalog and motion capture | simulation |
| 9 | `isaac_bridge` | Isaac Lab second engine | simulation |
| 10 | `agent` | inspection and grasp agent, twin service | agent |
| 11 | `perception_nn` | brick segmentation networks | agent |
| 12 | `vla` | policies, training, DAgger / GRPO / DSRL, sorting evaluation | policy learning |
| 13 | `experiments` | dual-engine experiment runner, triage | tools |
| 14 | `inventory` | data inventory | tools |
| 15 | `governance` | bronze / silver / gold trajectories | tools |
| 16 | `viewer` | Rerun and HTML viewers | tools |
| 17 | `apps` (new) | entry points that combine several layers | tools |

Compared with the five-group sketch agreed in chat, `policy_io` and `apps` are added because they are what removes the
`agent`↔`vla` cycle, and `catalog` and `tracking` sit lower because lower layers already use them.

### How each upward import is removed

| Today | Change |
|---|---|
| `agent`, `governance`, `inventory` → `experiments.contract` | Move the module to `core/contract.py`. |
| `agent` → `vla.{contract,client_policy,grasp_prior,lerobot_export,lerobot_video}` | Move these, plus `wire.py` and the HTTP server base of `server.py`, to `policy_io/`. |
| `vla.server` → `vla.models` (would point upward after that move) | The server base takes a predictor. The code that loads a checkpoint stays in `vla/server.py`. |
| `vla.client_policy` → `agent.student_rollout.PolicyStep` | Move the `PolicyStep` dataclass to `policy_io/step.py`. |
| `agent.twin_mcp` → `vla.sort_placer` | `TwinService` takes a `placer_factory` argument. `apps/mcp.py` and `experiments.runner` pass the SmolVLA placer in. `armigo-mcp` and the scripts that run `python -m digital_twin_armigo.agent.twin_mcp` switch to `apps.mcp`. |
| `agent.twin_record` → `viewer.live` | `twin_record` exposes `register_live_recorder(factory)`. Entry points register the viewer. If `ARMIGO_RERUN` is set and nothing is registered, it warns. |
| `agent.twin_record` → `inventory.taxonomy` | Move the module to `core/taxonomy.py` (standard library only). |
| `vla.dagger` → `governance.segments`, and `governance.segments` → `vla.eval_seeds` | Move them to `core/splits.py` and `core/eval_seeds.py`. |
| `isaac_bridge.client` → `agent.twin_mujoco.INITIAL_Q` | Move that constant to `mujoco_cell`. The three existing `INITIAL_Q` definitions come from different sources; they are merged only where a test shows equal values. |

There are no compatibility shims, as in the 2026-12-09 restructure: every in-repo reference is rewritten.

This table was checked by applying the moves to the current import graph with a script: the rows above are all the
upward imports there are.

A new test reads all imports in `src` with `ast`, including those inside functions, and fails on any import that goes
against the table. It replaces the two hand-written rules for `core` and `inspection`.

## 2. Assets

### Layout

```
src/digital_twin_armigo/assets/
  __init__.py            locator functions
  ASSETS.md              origin, author, license and local changes of every asset group
  licenses/              license texts of third-party assets
  robots/so101/mjcf/     from assets/so101_mjcf
  robots/so101/usd/      from assets/so101_usd
  objects/meshes/        from assets/meshes
  objects/props/         from assets/props
  scene/                 from config/sim
assets/blender/          stays: source art, not installed; the showcase site links to its images
```

The installed part is about 27 MB before compression. Two small configs that library code needs move next to their
users as package data: `config/vla/grader_reference.json` (`agent`) and `config/experiments/precursor_thresholds.json`
(`experiments`). Benchmark suites in `config/agent_bench` and `config/vla` stay in the repo.

### Interface

```python
from digital_twin_armigo import assets

assets.mesh("duplo_2x4")                  # Path to a packaged mesh
assets.prop("green_plate")                # Path to a packaged USD prop
assets.scene_config("physics_params")     # Path to a packaged scene JSON
assets.robot_usd()                        # Path to the robot USD
assets.robot_workdir()                    # writable folder holding so101.xml and its meshes
```

- Unknown names raise `AssetNotFoundError` listing the valid names.
- `assets` imports nothing else from the library. `core` is the only foundation package that depends on it.
- The constants `ASSETS_DIR`, `SIM_ASSETS_DIR`, `SO101_MJCF_DIR` and `CONFIG_DIR` are removed and their users rewritten.

### Writable robot folder

`robot_workdir()` copies the packaged robot files once to `<cache>/so101-<first 12 hex of content hash>/` and returns
that folder. `Cell` then works as it does now: same files, same relative paths, same XML. The package itself is never
written to.

- Cache root: `ARMIGO_CACHE_DIR`, otherwise the user cache folder of the OS.
- The copy goes to a temporary folder that is then renamed, so up to 16 parallel workers can start at once. A worker
  that loses the race uses the winner's copy.
- A changed model gets a new hash and so a new folder. An incomplete copy is detected and rebuilt.

### Provenance

| Asset | Origin | License |
|---|---|---|
| `robots/so101/mjcf` | MuJoCo Menagerie `robotstudio_so101`, commit `370c4396`, plus the wrist camera mount | Apache-2.0 (checked upstream at that commit) |
| `robots/so101/usd` | Converted from that MJCF with MuJoCo USD Converter 0.6.1, physics adapted here | Apache-2.0, derived |
| `objects/meshes/plate_200mm`, plate props | Generated by `assets/blender/plate_bowl/plate_bowl_showcase.py` | project license |
| `objects/meshes/duplo_*`, brick props | Generated by `core/brick_mesh.py` | own work, same license as the code |

Provenance files stay outside the hashed folders, so the asset hash in experiment identities does not change.

## 3. Settings instead of machine paths

`core/settings.py` is the only place that resolves machine-specific values. Order: explicit argument, environment
variable, `armigo.local.toml` in the repo root or current folder (git-ignored), and then a clear error that names the
variable. No library default points to a drive.

| Variable | Replaces |
|---|---|
| `ARMIGO_DATA_ROOT` | `D:/Armigo_data_v2` |
| `ARMIGO_SCRATCH_DIR` | `F:/scratch/...` |
| `ARMIGO_ANOMALY_PYTHON` | `E:/venvs/armigo-anomaly/...` |
| `ARMIGO_ISAAC_PYTHON` (exists) | `E:/il/v/...` |
| `ARMIGO_LEROBOT_PYTHON` (exists) | `E:/il/lerobot/...` |
| `ARMIGO_POLICY_PYTHON` | `E:/il/lerobot-cuda/...` |
| `ARMIGO_DETECTOR` | `results/.../sup*.json` defaults |
| `ARMIGO_BRICKSEG_ONNX` | `E:/Armigo_data_v3/...` |

The current values go into `armigo.local.toml` on this machine, so existing commands keep working here. An
`armigo.local.example.toml` with placeholders is committed. Frozen run scripts in `results/` keep their original paths.

Code that needs a checkout (git state, benchmark suites) calls `settings.repo_root()`, which raises a clear error when
the library is installed without one. The sealed-seed guard must never weaken outside a checkout: its ranges already
live in code and equal the manifest today, so `core/splits.py` uses the code values and a repo test checks that the
manifest agrees.

### Server processes

The Isaac and policy servers run in separate Python environments. Their code moves into the package
(`isaac_bridge/server.py`, `vla/sort_policy_server.py`) and is started from there. The old script paths stay as thin
wrappers because recorded run scripts call them.

The defect score server stays in `scripts/anomaly/`: it imports a chain of training scripts, and it is useless without
the unpublished detector weights. It and the two recording jobs of `catalog.jobs` need a checkout and say so when there
is none.

## 4. Splitting large modules

Pure moves with no logic change. Each split is its own commit.

- `agent/twin_mujoco.py`: free functions go to `cases.py`, `params.py` and `motion.py`. `TwinMujoco` is assembled from
  mixins, one file each: perception, planning and decisions, wrist and bottom capture, localisation and grasp, review,
  recovery and checkpoints, placement, evaluation. Mixins keep `self` and method overriding exactly as they are, which
  matters because `StudentTwin`, `ExpertTracer` and `TakeoverTwin` override these methods.
- `vla/sort_carry.py`: seeds and layouts, held-start capture, hand-off monitor, teacher, policy rollout, server
  management, evaluation summary.
- `vla/dagger.py`: case guards, shadow segment generators, takeover gate, takeover twin, dataset conversion.

Target: no module in these three areas above about 800 lines. Other large modules stay as they are.

## 5. Release files

- `LICENSE` for the code. Recommended: Apache-2.0, the same as the robot model. `NOTICE` and `ASSETS.md` for credits.
- `pyproject.toml`: license, authors, URLs, classifiers, version 0.2.0. The sdist holds only `src`, `tests`, `config` and
  the release files; it leaves out `results`, `showcase`, `graphify-out` and the site pages.
- README for outside users: what it is, what it is not (no real-robot evaluation), install, a five-minute example, the
  layer table, how to cite. Current developer notes move to `CONTRIBUTING.md`.
- `examples/01_simulate_episode.py` (scripted expert) and `examples/02_inspect_with_oracle.py` (visibility oracle). Both
  run with the `mujoco` extra only, without model weights or a GPU server.
- `scripts/media/export_agent_logs.py` is removed. It exists to copy raw session transcripts into the repo.
- CI: the layer test, plus a job that builds the wheel, installs it into a clean environment, changes to an empty
  folder, and builds and steps a cell without rendering.

## 6. Order of work

Every step ends with ruff and the full test suite, and lands as its own commit or small group of commits.

1. `assets` package, writable robot folder, scene configs.
2. `core/settings.py`, machine paths, server processes.
3. Layer moves, `policy_io`, `apps`, layer test.
4. Module splits.
5. Release files, examples, wheel test in CI; update `docs/ARCHITECTURE.md`; rebuild the knowledge graph.

Steps 1 to 3 change import paths. Other checkouts and running experiments should finish first.

## 7. Verification

1. Full suite: same 1432 passed, 32 skipped, 1 xfailed, plus the new tests, with MuJoCo rendering on the RTX 5090.
2. `assets_sha256` and `config_sha256` from `runtime.snapshot.current_identity` are equal before and after step 1.
3. A fixed set of episodes (scripted agent, 8 layouts, normal and drifted camera) has identical joint trajectories and
   outcomes before and after steps 1, 3 and 4. Images are not compared, because renders on the 5090 are not bitwise
   repeatable.
4. The wheel test passes on Linux in CI and on Windows locally.
5. No drive-letter path is left in `src`, or in `scripts`, `tests` and `config` outside comments.

### Known side effects

- `code_sha256`, and the asset hash written by `catalog.capture` (it includes file paths), change once.
- Calibration cache entries miss once, because their key includes the source of `handeye_rig.py`.
- Notes, MLflow parameters and shell history that name old module paths will not run as written.

## Decisions

Taken by the owner on 2026-12-20:

- **Git history** is rewritten once, before step 1, to drop files that are not meant for the release. Commit ids change.
  The site and the docs are updated to the new ids; experiment records keep the old ones. The map from old to new ids is
  kept outside the repository.
- **Failure videos**: the ten files that the site does not use are deleted. Their JSON and NPZ records stay.
- **Model weights** will be published on Hugging Face. The library side is a resolver in `core/settings.py`: a local
  path first, then a pinned Hugging Face revision with a checksum, downloaded into the cache folder through an optional
  `hub` extra. The upload itself, the repository name and the model cards are a separate task. Until then, outside
  users run the oracle detector.

- **Brick meshes** are generated. The first three STL files came from a repository without a license, so they and
  everything made from them are removed, from the history too. `core/brick_mesh.py` computes the bricks from nominal
  dimensions, `scripts/sim/make_brick_meshes.py` writes the OBJ and STL files, and the USD props and Blender scenes are
  rebuilt from those.

Still open:

1. **Code license.** Recommended: Apache-2.0. Needed for step 5.
