# Changelog

There is no tagged release yet. `main` is the version to use.

## Unreleased

### Added

- Apache-2.0 licence, public model weights on Hugging Face, public seed lists and the commands that rerun the three rounds of the improvement loop.
- Instructions to run the ACT and SmolVLA policies with the published weights.
- One place for the locations of weights, environments and run folders: environment variables or `~/.armigo/local.json`.
- CI runs all tests that need no rendering, and the quick start on Linux.
- Console commands name the missing extra when an optional package is not installed.

### Changed

- The installed wheel contains its models and settings and no longer writes into the Python environment.
- Rendered episodes are reused only when the request, the code (`core` and `mujoco_cell`) and the models are the same. Episodes rendered by an older version are rendered again.
- The calibration cache key covers the code, the models and the library versions, so old entries are computed again.

### Fixed

- Two workers can no longer run the same job, and parallel submissions cannot pass the run budget.
- A second agent server on the same `--out` folder is refused.
- Incomplete or non-finite replies of a policy server count as a policy fault, so the scripted moves take over.
- `armigo-data import` and `verify` read every array of an observations file, also in recordings without hashes. An import with missing or damaged files keeps the sound rows, lists the bad ones and exits with 1; importing again after a repair refreshes the rows.
- Reading the physical events of an episode for the failure audit no longer accepts pickled data, which could run code from a run folder.
- `armigo-data export` reports a busy worker and ends jobs whose worker died.
