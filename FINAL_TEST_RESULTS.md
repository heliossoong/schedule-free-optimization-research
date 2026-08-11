# Final FashionMNIST Test Results

## Integrity status

The one-time test stage completed all 21 locked evaluations. Every evaluation used exactly 10,000 samples and produced finite metrics. The consumption record is complete, and `selection_changed_after_test=false`. No learning rate, epoch, checkpoint, optimizer recipe, or BN treatment was changed after seeing test results.

## E1 final generalization

| Method | LR | Threshold epoch | Threshold time | Mean test accuracy ± SD | Mean test NLL ± SD |
|---|---:|---:|---:|---:|---:|
| AdamW constant | 1e-3 | 4.00 | 45.74 s | 91.820% ± 0.403 pp | 0.25034 ± 0.00342 |
| AdamW cosine | 3e-3 | 3.67 | 42.32 s | **92.580% ± 0.092 pp** | 0.25056 ± 0.00564 |
| AdamW Schedule-Free | 5e-3 | **2.00** | **22.93 s** | 92.303% ± 0.172 pp | 0.25776 ± 0.03196 |

Schedule-Free remains the fastest method to the preregistered validation threshold, but cosine has the highest mean test accuracy by 0.277 percentage points. Faster threshold attainment therefore did not imply better final generalization. Constant AdamW's mean test NLL is numerically 0.00022 below cosine, a difference too small relative to the across-seed variation to motivate a new ranking—and test was not allowed to change selection in any case.

Schedule-Free seed 0 had test NLL 0.29455 while seeds 1 and 2 had 0.23685 and 0.24189, explaining its larger NLL standard deviation. The run remains included; no post-test exclusion or rerun was performed.

## E2 BatchNorm test deltas

| Optimizer | Direct test acc. | BN-only test acc. | Acc. delta | Direct test NLL | BN-only test NLL | NLL delta |
|---|---:|---:|---:|---:|---:|---:|
| Schedule-Free | 92.673% | 92.610% | -0.063 pp | 0.24821 | 0.25380 | +0.00559 |
| AdamW constant control | 91.770% | 91.780% | +0.010 pp | 0.23849 | 0.24179 | +0.00330 |

For Schedule-Free, BN-only recalibration reduced test accuracy in all three seeds by 0.09, 0.09, and 0.01 percentage points, while NLL increased by 0.00482, 0.00574, and 0.00622. These paired effects remain below the preregistered validation magnitudes of 0.20 percentage points and 0.01 NLL. The constant control also remains below both magnitudes. Test results therefore do not overturn the validation-stage RQ3 conclusion: the observed BN-statistics effect is small in this setting.

## Research-question conclusions

- **RQ1:** Yes, for the registered 90% validation threshold on this CNN, Schedule-Free reached the target earlier in epochs and synchronized MPS time.
- **RQ2:** No. Faster threshold attainment did not imply the highest mean test accuracy, lowest checkpoint NLL, or lower full-budget wall-clock cost.
- **RQ3:** Correct BN recalibration changed both validation and test metrics, but the paired changes stayed below the registered practical-effect thresholds and did not change the study conclusion.

## Scope boundary

These results apply to FashionMNIST, this 421,546-parameter CNN, three seeds, 14 epochs, the locked learning-rate grids, and the tested MPS software stack. E2 did not include a BN-specific learning-rate search, so its optimizer-level accuracy difference is not a fair BN optimizer comparison.
