# Armigo Digital Twin

A digital twin of a sorting cell with an SO-101 robot arm. The arm picks up a toy brick, looks at all six faces for a black cross, and puts the brick into the green or the pink bowl. The repository holds the MuJoCo cell, a second engine (Isaac Lab / PhysX), the inspection agent, and the training and evaluation code of the learned policies.

**All results are from simulation.** The full sorting loop has not run on a real arm.

- Project page: <https://lemonterminator.github.io/Armigo/>
- Model weights: [brick detector](https://huggingface.co/LemonTerminator/armigo-brick-detector), [ACT grasp policy](https://huggingface.co/LemonTerminator/armigo-act-grasp), [SmolVLA sort policy](https://huggingface.co/LemonTerminator/armigo-smolvla-sort)

## Install

You need Git and [uv](https://docs.astral.sh/uv/). uv installs Python (3.12 or newer) if it is missing.

```bash
git clone https://github.com/Lemonterminator/Armigo.git
cd Armigo
uv sync --extra mujoco --extra agent --extra twin --extra catalog
```

Run every command below from the repository root. The examples were tested on Windows 11 with an NVIDIA GPU. On Linux, CI runs the quick start with software rendering; the agent and the policies have not been tested there.

## Quick start: simulate and render

No weights and no GPU server are needed. Use a new `--out` folder for each `simulate` run.

```bash
uv run --no-sync armigo-sim simulate --camera config/sim/top_camera_joint.json --prior config/sim/prior_grasp.json --out results/my_sim --episodes 3 --seed 0
uv run --no-sync armigo-sim render --camera config/sim/top_camera_joint.json --sim results/my_sim --out results/my_render --views 1 --stride 5
```

The first command prints one line per episode. It worked if every line ends with `success=True`:

```
INFO simulated sim_0000: 567 frames, green bowl, face 4, grasped=True, shown=2 poses (best 203 px), success=True
```

The second command writes one `.npz` file per episode with images of four cameras, joint states and actions, plus `index.json`. Three episodes take about 90 MB.

To browse the episodes, import them into the local catalog and open <http://127.0.0.1:8765>. Stop the server with Ctrl+C.

```bash
uv run --no-sync armigo-data import results/my_render/index.json
uv run --no-sync armigo-data serve --port 8765
```

If an episode file is missing or damaged, the import keeps the others, stores that episode as `UNKNOWN`, lists it under `errors` and exits with code 1. Restore the file and run the same import again; `armigo-data verify --ids <id>` checks single episodes.

## Run the inspection agent

The agent decides where to look, asks the detector whether it sees a cross, and picks the bowl. The detector runs in its own Python environment, because it needs PyTorch.

```bash
uvx --from huggingface_hub hf download LemonTerminator/armigo-brick-detector --local-dir models/detector
uv venv --python 3.12 .venv-detector
uv pip install --python .venv-detector torch timm opencv-python-headless scikit-learn --torch-backend auto
```

Armigo finds `.venv-detector` by itself. Run four test episodes:

```bash
uv run --no-sync armigo-mcp run --headless --detector models/detector/sup-v7bot.json --suite config/agent_bench/dev4.json --out results/my_agent
```

This took about 45 seconds on an RTX 5090. The summary at the end should show `"episodes": 4` and `"successes": 4`. Each `case-*` folder holds the event log and the pictures behind every decision.

The run uses fixed decision rules. With `--use-llm --llm-url <url> --model <name>` a language model behind an OpenAI-compatible server makes the open decisions instead; `scripts/agent/serve_armigo_qwen.sh` shows the vLLM setup used here.

## Run the learned policies

Here the ACT policy grasps the brick and SmolVLA carries it to the bowl; scripted moves do the rest and take over when a policy fails. You need the detector and its environment from the section above, an NVIDIA GPU, and a third environment with [LeRobot](https://github.com/huggingface/lerobot):

```bash
uvx --from huggingface_hub hf download LemonTerminator/armigo-act-grasp --local-dir models/act
uvx --from huggingface_hub hf download LemonTerminator/armigo-smolvla-sort --local-dir models/smolvla
uvx --from huggingface_hub hf download HuggingFaceTB/SmolVLM2-500M-Video-Instruct --include "*.json" --include "*.txt" --include "*.jinja"
uv venv --python 3.12 .venv-lerobot
uv pip install --python .venv-lerobot "lerobot[smolvla]==0.6.0" "torch==2.11.0" "transformers==5.5.4" --torch-backend auto
```

The third download is the tokenizer and the model settings SmolVLA is built from. Then run four full episodes:

```bash
uv run --no-sync python scripts/experiments/e2e/run_arms.py --suite e2e_smoke_16 --batch try --arms C --case-limit 4 --workers 4 --detector-spec models/detector/sup-v7bot.json --root results/my_policies
```

This took under 3 minutes on an RTX 5090, and all four episodes ended with `SUCCESS`. `--arms B` uses the scripted grasp and only SmolVLA; this is the arm behind the published 784 of 800. The policies are trained on a green and a pink bowl; SmolVLA does not follow the names of other colours.

## Where Armigo looks for files

Weights, the other Python environments and run folders have default places inside the repository, as used above. To keep them elsewhere, set an environment variable (`ARMIGO_ANOMALY_PYTHON`, `ARMIGO_LEROBOT_PYTHON`, `ARMIGO_ISAAC_PYTHON`, `ARMIGO_MODELS`, `ARMIGO_SCRATCH`, `ARMIGO_RUNS`) or write the paths into `~/.armigo/local.json`:

```json
{"lerobot_python": "D:/envs/lerobot/Scripts/python.exe", "scratch": "D:/armigo-scratch"}
```

The full list is in `src/digital_twin_armigo/core/local_paths.py`.

## Rerun the experiments

[docs/REPRODUCE.md](docs/REPRODUCE.md) has the commands that rerun the three rounds of the improvement loop, before and after each fix. The seeds of the main published experiments are in `config/seeds/`.

## What is not covered yet

- **Training ACT and SmolVLA** again: the scripts are in `scripts/vla`, but their demonstrations are not published and have to be generated first.
- **Isaac Lab** scripts are in `scripts/isaac` and need an NVIDIA GPU and an Isaac Lab installation.
- **Raw per-episode data** of the published experiments is not included.

## Layout

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full map and layering rules.

- `src/digital_twin_armigo/`: the library
- `scripts/<area>/`: command-line entry points
- `tests/<package>/`: pytest suite that mirrors the library; `tests/repo/` holds repository checks
- `config/`, `assets/`: configs and models
- `results/`: compact experiment records
- `docs/`: write-ups and diagrams

## Development

Bug reports and pull requests are welcome; [CONTRIBUTING.md](CONTRIBUTING.md) explains how.

`uv sync` also installs the test tools. Code uses tab indentation and a line length of 120.

```bash
uv run --no-sync ruff check src tests
uv run --no-sync ruff format --check src tests
uv run --no-sync pytest tests/repo/test_repo_invariants.py
```

[docs/TESTING.md](docs/TESTING.md) describes the full suite. Tests import `repo_paths`, so to run a test file with `python` directly, put `src` and `tests` on `PYTHONPATH`.

## License

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). The SO-101 robot model comes from MuJoCo Menagerie and The Robot Studio, also under Apache-2.0; [assets/ASSETS.md](assets/ASSETS.md) lists the origin of every asset.
