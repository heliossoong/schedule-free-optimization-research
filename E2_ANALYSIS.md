# E2 Analysis — BatchNorm Calibration at the Schedule-Free Evaluation Point

## Controlled comparison

E2 used six BatchNorm models: AdamWScheduleFree `5e-3` and constant AdamW `1e-3`, each with seeds 0, 1, and 2. These learning rates were inherited from E1 and were not retuned for BN. The constant-AdamW branch is therefore a negative control, not a fair optimizer-ranking experiment.

For each best checkpoint, three models were cloned from the same state:

1. `direct`: training-time BN statistics, evaluated directly.
2. `naive_recalibration`: all modules in train mode, including Dropout.
3. `bn_only_recalibration`: model in eval mode with only BN layers switched to train.

Both recalibration paths reset BN running statistics, used a cumulative average over all 55,000 training samples in fixed order, and ran under `torch.inference_mode()`. All parameter and non-BN-buffer hashes match across conditions.

## Results

| Optimizer | Condition | Validation accuracy mean ± SD | Validation NLL mean ± SD |
|---|---|---:|---:|
| Schedule-Free | Direct | 93.380% ± 0.197 pp | 0.21384 ± 0.00573 |
| Schedule-Free | Naive | 93.413% ± 0.231 pp | 0.21366 ± 0.00660 |
| Schedule-Free | BN-only | 93.413% ± 0.283 pp | 0.21664 ± 0.00711 |
| AdamW constant control | Direct | 92.547% ± 0.306 pp | 0.20898 ± 0.00269 |
| AdamW constant control | Naive | 92.600% ± 0.314 pp | 0.20877 ± 0.00251 |
| AdamW constant control | BN-only | 92.613% ± 0.331 pp | 0.21071 ± 0.00258 |

Schedule-Free BN-only minus direct accuracy changed by -0.08, +0.14, and +0.04 percentage points across seeds. The mean was +0.033 points and direction agreement was 2/3, below the registered requirement. NLL increased in all three seeds by 0.00280 on average, below the registered magnitude threshold of 0.01. Constant AdamW also failed both material-effect thresholds.

## RQ3 conclusion

The registered criterion is not met. On this small CNN and FashionMNIST protocol, stale BN statistics do not produce a validation bias large or consistent enough to call practically significant. This is an absence of evidence for a material effect, not proof that the bias is zero.

Naive and BN-only calibration generated different BN-buffer hashes in every paired checkpoint, confirming that active Dropout changes the statistics reaching the second BN layer. The resulting validation differences were small here. A deeper BN network, stronger Dropout, data augmentation, or distribution shift may behave differently.

## Integrity evidence

- 6/6 training runs completed 14 epochs; all metrics finite; zero failures.
- 18/18 condition evaluations completed.
- Parameters and non-BN buffers match across every three-way comparison.
- Naive calibration activated Dropout in 6/6 cases; BN-only calibration kept it in eval mode in 6/6 cases.
- Each recalibration used exactly 55,000 training examples.
- FashionMNIST test was not constructed or evaluated.
