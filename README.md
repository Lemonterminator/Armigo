# Armigo Digital Twin

SO-101 sorting cell digital twin: MuJoCo and Isaac Lab/PhysX simulation, inspection agent, data governance, and hierarchical VLA distillation.

- **Python & imports**: `E:/digital_twin_armigo/.venv/Scripts/python.exe` with `PYTHONPATH=src` (pytest uses `pythonpath = ["src", "tests"]` in `pyproject.toml`; tests import `repo_paths`, so direct `python tests/...` runs need `PYTHONPATH=src;tests`).
- **Lint & format**: `ruff check src tests` and `ruff format --check src tests` (tab indentation, line length 120).
- **Contract & invariant checks**: `pytest tests/repo/test_repo_invariants.py` (executable checks enforce UTF-8/LF, package boundaries, disjoint splits/sealed/reserved seeds, contract types, anti-leakage guards, and event predicates).

## Layout

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full map and layering rules.

- `src/digital_twin_armigo/` — library (`core/` shared NumPy foundations, `inspection/`, `mujoco_cell/`, `isaac_bridge/`, `runtime/`, `agent/`, `vla/`, `experiments/`, `governance/`, …)
- `scripts/<area>/` — command-line entry points
- `tests/<package>/` — pytest suite mirroring the library; `tests/repo/` holds repository invariants
- `config/`, `assets/` — configs and models; `results/` — compact experiment records; `docs/` — write-ups and diagrams

## License

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). The SO-101 robot model comes from MuJoCo Menagerie and The Robot Studio, also under Apache-2.0; [assets/ASSETS.md](assets/ASSETS.md) lists the origin of every asset.
