# Final Test Protocol — Ready for One-Time Authorization

## Purpose

The official FashionMNIST test split will be used once, after E1 selections and E2 calibration conclusions are frozen. Test metrics may describe final generalization but may not change optimizer recipes, learning rates, epochs, checkpoints, BN handling, figures, or statistical rules.

## Locked evaluation set

The plan contains 21 evaluations:

- E1: three selected optimizers × three seeds = 9 no-BN checkpoints.
- E2 direct: two optimizers × three seeds = 6 BN checkpoints with training-time statistics.
- E2 BN-only: the same six checkpoint weights after the already-registered train-only recalibration.

Naive recalibration is excluded from final test because it is a diagnostic of Dropout interference, not the registered correct evaluation path.

## Pre-test preparation

Before constructing the test dataset, the runner will:

1. Revalidate every result and checkpoint SHA256, config digest, epoch, and optimizer mode.
2. Reconstruct the locked 55,000-sample training split.
3. Reproduce E2 BN-only recalibration under `torch.inference_mode()` with Dropout in eval mode.
4. Require the resulting parameter and BN-buffer hashes to match the frozen E2 analysis.
5. Materialize all 21 evaluation model states on CPU.

If any check fails, the runner exits without constructing or iterating the test dataset.

## Test access and metrics

Only a valid `final_test.locked.json` plus explicit `--allow-test` can produce a permit for `FashionMNIST(train=False)`. The test transform uses the mean and standard deviation estimated from the 55,000 training samples. The loader is sequential, batch size 128, `drop_last=False`, and `num_workers=0`.

Each frozen model is evaluated with `model.eval()` and `torch.inference_mode()`. NLL is accumulated with `reduction="sum"` and divided by exactly 10,000 samples; accuracy uses total correct divided by 10,000. Results are reported per seed and as mean ± sample SD.

## One-time consumption

Immediately before constructing the test dataset, the runner creates `results/final_test/consumption.json`. Its existence prevents a second ordinary invocation. The result record explicitly states that selection did not change after test. A failed or partial access remains visible and cannot be silently retried.

Current status: ready preparation only. `FashionMNIST(train=False)` has not been constructed or evaluated. User authorization phrase required for the next gate: `锁定并一次性评估 test`.
