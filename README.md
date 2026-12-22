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

Run every command below from the repository root. The examples were tested on Windows 11 with an NVIDIA GPU. On Linux, rendering uses EGL and has not been tested.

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

## Run the inspection agent

The agent decides where to look, asks the detector whether it sees a cross, and picks the bowl. The detector runs in its own Python environment, because it needs PyTorch.

```bash
uvx --from huggingface_hub hf download LemonTerminator/armigo-brick-detector --local-dir models/detector
uv venv --python 3.12 .venv-detector
uv pip install --python .venv-detector torch timm opencv-python-headless scikit-learn --torch-backend auto
```

Tell Armigo where that Python is:

```powershell
$env:ARMIGO_ANOMALY_PYTHON = ".venv-detector/Scripts/python.exe"   # Windows PowerShell
```

```bash
export ARMIGO_ANOMALY_PYTHON=.venv-detector/bin/python              # Linux
```

Then run four test episodes:

```bash
uv run --no-sync armigo-mcp run --headless --detector models/detector/sup-v7bot.json --suite config/agent_bench/dev4.json --out results/my_agent
```

This took about 45 seconds on an RTX 5090. The summary at the end should show `"episodes": 4` and `"successes": 4`. Each `case-*` folder holds the event log and the pictures behind every decision.

The run uses fixed decision rules. With `--use-llm --llm-url <url> --model <name>` a language model behind an OpenAI-compatible server makes the open decisions instead; `scripts/agent/serve_armigo_qwen.sh` shows the vLLM setup used here.

## Rerun the experiments

[docs/REPRODUCE.md](docs/REPRODUCE.md) has the commands that rerun the three rounds of the improvement loop, before and after each fix. The seeds of the main published experiments are in `config/seeds/`.

## What is not covered yet

- **ACT and SmolVLA** need a separate LeRobot environment, and several of their scripts still hold paths of the author's machine.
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

`uv sync` also installs the test tools. Code uses tab indentation and a line length of 120.

```bash
uv run --no-sync ruff check src tests
uv run --no-sync ruff format --check src tests
uv run --no-sync pytest tests/repo/test_repo_invariants.py
```

[docs/TESTING.md](docs/TESTING.md) describes the full suite. Tests import `repo_paths`, so to run a test file with `python` directly, put `src` and `tests` on `PYTHONPATH`.

## License

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). The SO-101 robot model comes from MuJoCo Menagerie and The Robot Studio, also under Apache-2.0; [assets/ASSETS.md](assets/ASSETS.md) lists the origin of every asset.
