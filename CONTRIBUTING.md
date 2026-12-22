# Contributing

Bug reports, questions and pull requests are welcome. English and Chinese are both fine.

## Report a problem

Open an [issue](https://github.com/Lemonterminator/Armigo/issues) with the command you ran, what you expected, the full output, and your operating system, graphics card and commit (`git rev-parse HEAD`). Remove private paths and tokens from logs first.

If one simulated episode looks wrong, add its seed and suite. That is usually enough to repeat it.

## Set up

```bash
git clone https://github.com/Lemonterminator/Armigo.git
cd Armigo
uv sync --extra mujoco --extra agent --extra twin --extra catalog
```

## Before you open a pull request

```bash
uv run --no-sync ruff check src tests
uv run --no-sync ruff format src tests
uv run --no-sync pytest -n 6 -m "not slow"
```

The tests render with MuJoCo and need a graphics driver. CI runs the checks and the tests that need no rendering. Tests that need weights or a detector environment are skipped when these are missing. [docs/TESTING.md](docs/TESTING.md) has the details.

- Keep one topic per pull request, and add a test for a bug fix or a new behaviour.
- Code uses tab indentation and lines of up to 120 characters.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) says where a module belongs and which package may import which.
- Do not write paths of your own machine into the code. Use `digital_twin_armigo.core.local_paths`.
- Do not commit datasets, videos of whole runs or model weights.

## Claims about results

- Say whether a number comes from simulation or from a real robot.
- Choose seeds that no training or tuning run has used, and add them to `config/seeds/manifest.csv`.
- Compare the old and the new version on the same layouts, and give the counts, not only the percentage.

By sending a pull request you agree that your contribution is licensed under [Apache-2.0](LICENSE).
