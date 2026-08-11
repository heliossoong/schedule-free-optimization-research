# Milestone 05B — Final Test Consumed and Verified

## One-time access

- User authorization: `锁定并一次性评估 test`
- Authorization-lock internal SHA256: `ac5a9fcd04b0532c1e808ff31d2903858a409fa7dbd6d886d6ed115d727e46c0`
- Test consumption started: 2026-08-11 12:03:05 +08:00
- Completed: 2026-08-11 12:03:16 +08:00
- Prepared models: 21
- Completed evaluations: 21/21
- Samples per evaluation: 10,000
- Non-finite metrics or failures: 0

All E2 BN-only models were recalibrated and hash-checked using training data before test construction. The consumption record now prevents an ordinary second invocation.

## Selection discipline

The test result record states `test_results_used_for_selection=false` and `selection_changed_after_test=false`. Cosine remains the validation-selected overall recipe; no post-test checkpoint, LR, epoch, or BN rule changed.

## Main outcome

Cosine achieved the highest E1 mean test accuracy at 92.58%, while Schedule-Free reached the validation threshold fastest but achieved 92.30% mean test accuracy. E2 paired BN-only effects remained below the registered magnitude thresholds on test, consistent with the validation conclusion.

## Next milestone

Finalize the 4–6 page report, README reproduction path, advisor brief, two-minute Chinese statement, likely advisor questions, complete result table, and final reproducibility lock. No additional test evaluation is permitted by the ordinary workflow.
