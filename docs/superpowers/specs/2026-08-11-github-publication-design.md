# GitHub Public Release Design

Date: 2026-08-11
Owner: `@heliossoong`

## Goal

Publish the completed Schedule-Free optimization study as a compact public GitHub repository that demonstrates experimental rigor, PyTorch engineering, multi-seed analysis, and reproducibility without publishing training data, local environments, or model checkpoint binaries.

## Repository

- Owner/name: `heliossoong/schedule-free-optimization-research`
- Visibility: public
- Default branch: `main`
- Description: `Strict-validation PyTorch reproduction of Schedule-Free AdamW with multi-seed comparison and BatchNorm recalibration.`
- Topics: `pytorch`, `deep-learning`, `optimization`, `schedule-free`, `batch-normalization`, `reproducibility`, `fashion-mnist`, `mps`

## Published scope

The repository includes source code, configs, tests, scripts, preregistration and result locks, all scalar JSON/CSV results, the E1 workbook, figures, report, advisor brief, limitations, upstream audit, reproducibility guide, and failure analysis.

The repository excludes FashionMNIST/MNIST files, `.venv`, caches, compiled files, IDE state, logs, workbook inspection traces, and all `*.pt`, `*.pth`, or `*.ckpt` files. This reduces the public snapshot from roughly 358 MiB to about 3 MiB.

Historical result records retain their original absolute checkpoint-path strings because rewriting locked provenance would make the release diverge from the research artifacts. These strings contain no credentials, and the referenced checkpoint binaries are excluded.

## Test behavior

The original completed workspace retains its historical `35 passed` result. In the public snapshot, the test that rebuilds the final-test plan from checkpoint binaries will skip when those binaries are absent, with an explicit reason. The expected clean-clone result is `34 passed, 1 skipped`; no scientific assertion or result artifact changes.

The read-only verifier must still confirm:

- E1: 27 runs and 378 epochs;
- E2: six runs, 84 epochs, and 18 calibration conditions;
- final test: 21 evaluations of 10,000 samples;
- test results were not used for selection;
- the locked final-result digest is unchanged;
- no dataset is loaded during audit.

## Documentation integrity

The scientific `final_results.locked.json` remains byte-for-byte unchanged. The source workspace's documentation lock is excluded because the public README and release notes differ. After public-release edits and tests pass, a new public documentation lock will hash the released README, report, release notes, figures, and verifier.

## Git and GitHub flow

The release lives in an independent Git repository so the surrounding learning workspace cannot be staged accidentally. Only non-ignored files are committed. After local tests, artifact verification, secret scanning, and staged-file size inspection pass, the repository is created under `@heliossoong` and `main` is pushed. The remote page, visibility, default branch, topics, and latest commit are then verified.

No pull request is needed for the initial publication because the new repository has no prior default-branch history.

## Licensing boundary

The pinned upstream `schedule_free` dependency remains attributed to its authors and Apache-2.0 license in `UPSTREAM.md`. No separate license is assigned to this project's original code in the initial release because the owner has not selected one; a repository-level license can be added later as an explicit author decision.

## Failure handling

- If GitHub authentication is invalid, stop before remote creation and ask the owner to reauthenticate `gh`.
- If the target repository already exists, inspect it and stop rather than overwrite or force-push.
- If any tracked file contains a credential or exceeds GitHub's file-size limit, stop before committing or pushing.
- Never force-push, delete a remote repository, or rewrite the locked scientific results.
