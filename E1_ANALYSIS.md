# E1 Analysis: Fair Optimizer Comparison without BatchNorm

## Evidence boundary

This analysis uses only the fixed FashionMNIST 55,000/5,000 train/validation split. It validates 27 formal runs against the locked manifest and does not construct or evaluate the official test dataset. Results are therefore validation-only.

## Preregistered selections

| Optimizer | Selected LR | Mean best val. accuracy | Mean checkpoint NLL | Threshold epoch | Threshold time | Full e2e time |
|---|---:|---:|---:|---:|---:|---:|
| AdamW constant | 1e-3 | 92.32% ± 0.16 pp | 0.2276 | 4.00 ± 1.00 | 45.74 ± 11.47 s | 192.16 ± 2.51 s |
| AdamW cosine | 3e-3 | 92.90% ± 0.03 pp | **0.2186** | 3.67 ± 0.58 | 42.32 ± 6.45 s | 194.14 ± 0.52 s |
| AdamW Schedule-Free | 5e-3 | **92.93% ± 0.17 pp** | 0.2247 | **2.00 ± 0.00** | **22.93 ± 0.38 s** | 193.08 ± 0.46 s |

All threshold reach counts are 3/3 seeds. Standard deviations use the sample convention with denominator \(n-1\).

## RQ1: optimization speed

Under the registered 90% validation-accuracy threshold, Schedule-Free is faster in both epoch and synchronized MPS time. Its 22.93-second mean time-to-threshold is 45.8% below cosine and 49.9% below constant AdamW. The result is consistent across all three seeds: Schedule-Free reached the threshold at epoch 2 every time.

The claim is deliberately metric-specific. Full 14-epoch end-to-end costs are almost identical, so Schedule-Free only saves compute if a threshold-based stopping policy is actually used.

## RQ2: quality and cost are not the same outcome

Schedule-Free's 92.93% mean best validation accuracy is only 0.033 percentage points above cosine's 92.90%. The difference is inside the locked 0.10-point close band, so the next selection criterion applies. Cosine has lower checkpoint NLL, 0.2186 versus 0.2247, and becomes the validation-preferred recipe.

The E1 evidence therefore separates four outcomes:

1. **Early optimization speed:** Schedule-Free leads.
2. **Best validation accuracy:** Schedule-Free and cosine are practically close under the preregistered rule.
3. **Probability quality at the selected checkpoint:** cosine leads by mean NLL.
4. **Full-budget wall-clock:** no meaningful advantage appears among the three selected recipes.

Final generalization is unresolved because test remains untouched.

## Stability and failure-case rule

No non-finite or crashed formal run occurred. The fallback anomaly rule selected `adamw_constant_lr0p003_seed2`, whose maximum positive batch-loss jump was 11.9745; the 3e-3 constant recipe also produced the largest recorded gradient L2 norm, 68.0821. Its mean best validation accuracy was 90.89%, below the selected constant recipe's 92.32%. The observation is compatible with an overly aggressive constant learning rate, but it does not isolate a causal mechanism.

## Locked outputs

- Machine-readable analysis: `results/e1/analysis.json`
- Read-only selection record: `results/e1/selection.locked.json`
- Tables/workbook: `results/e1/tables/`
- Learning and diagnostic figures: `results/e1/figures/`
- Anomaly detail: `results/e1/FAILURE_ANALYSIS.md`

The selection-lock internal digest is `ed3fee84da370563889e1d19de3f67e21621a9710d219be73e4ea8f94d475dc8`. It freezes E2's inherited learning rates at Schedule-Free `5e-3` and constant AdamW `1e-3`, without using any test result.
