# Public Release Notes

This repository is a compact public snapshot of the completed research project. It is intended to expose the experimental protocol, implementation, tests, aggregate evidence, and audit trail without publishing machine-local environments or hundreds of megabytes of model binaries.

## Included

- PyTorch source code, experiment configs, CLIs, and unit tests;
- preregistration, selection, test-consumption, final-result, and documentation manifests;
- all 27 E1 and six E2 per-run JSON metric records;
- CSV/JSON summaries, plots, the E1 workbook, and the failure analysis;
- research report, reproducibility guide, upstream audit, advisor brief, and limitations.

## Excluded

- FashionMNIST and MNIST data files;
- `.venv/`, caches, compiled Python files, and local IDE state;
- `*.pt`, `*.pth`, and `*.ckpt` model/optimizer checkpoints;
- process logs and generated workbook-inspection traces.

The excluded checkpoint files account for most of the original project's roughly 358 MB size. The public snapshot is sufficient to inspect the reported scalar results and reproduce a fresh run, but it cannot reconstruct the exact trained tensors without rerunning the registered recipes.

## Provenance paths

Some locked JSON/CSV records contain absolute paths from the original workstation. They are ordinary provenance strings, contain no credentials, and point to checkpoint files that are not published. Rewriting those fields would make the historical files diverge from the hashes recorded at analysis time, so they are intentionally retained.

## Reproduction boundary

`scripts/verify_final_project.py` performs a read-only audit and does not load any dataset. A fresh experimental reproduction must use a new output directory and new locks. Do not delete the published one-time test consumption record or reinterpret the published test metrics as a new tuning signal.

The upstream `schedule_free` dependency is pinned to commit `70785b53e778d0e872c0bbb75ff4ee54ee10c291` and is distributed by its authors under Apache-2.0. See `UPSTREAM.md` for the exact upstream boundary.
