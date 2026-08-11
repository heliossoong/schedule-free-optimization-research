# Milestone 04 — E2 BatchNorm Calibration Complete

## Outcome

E2 completed six 14-epoch MPS runs and 18 same-weight BN-condition evaluations. All runs were finite, no failure occurred, and the official FashionMNIST test dataset remained untouched.

## Registered-effect decision

For Schedule-Free, correct BN-only recalibration changed mean validation accuracy by +0.033 percentage points with mixed seed direction and changed NLL by +0.00280 with 3/3 direction agreement. Neither the 0.20-point accuracy threshold nor the 0.01 NLL threshold was reached. Constant AdamW also failed both thresholds.

RQ3 is therefore recorded as a small effect or insufficient evidence under this protocol. The result cannot be written as proof that BN bias is zero.

## Engineering verification

- Six best checkpoints were evaluated at the correct parameter point.
- Every direct/naive/BN-only triplet used identical trainable weights and non-BN buffers.
- Naive calibration activated Dropout; BN-only calibration held Dropout in eval mode.
- Recalibration used all 55,000 training examples in deterministic order under `torch.inference_mode()`.
- Tables, JSON and `results/e2/figures/bn_calibration.png` were generated and visually inspected.

## Time and next gate

The training matrix used 1,611.6 seconds. Estimated cumulative project work is 7.0/30 hours, leaving about 23 hours. The next milestone prepares and hashes the final-test checkpoint list and statistics pipeline. It must stop before constructing `FashionMNIST(train=False)` until the learner explicitly authorizes one-time test consumption.
