# Armigo Digital Twin

SO-101 sorting cell digital twin: MuJoCo and Isaac Lab/PhysX simulation, inspection agent, data governance, and hierarchical VLA distillation.

- **Python & imports**: `E:/digital_twin_armigo/.venv/Scripts/python.exe` with `PYTHONPATH=src` (`tests` uses `pythonpath = ["src"]` in `pyproject.toml`).
- **Lint & format**: `ruff check src tests` and `ruff format --check src tests` (tab indentation, line length 120).
- **Contract & invariant checks**: `pytest tests/repo/test_repo_invariants.py` (executable checks enforce UTF-8/LF, package boundaries, disjoint splits/sealed/reserved seeds, contract types, anti-leakage guards, and event predicates).
