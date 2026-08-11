# Milestone 03 — E1 Completion, Analysis, and Selection Lock

## Outcome

E1 is complete. All 27 preregistered runs finished 14 epochs on MPS, producing 378 epoch records. All metrics are finite, no run failed, and FashionMNIST test access remains false.

## Verification performed

- Matched every run to the locked 27-run plan and configuration digest.
- Rechecked split, initialization, and all per-epoch batch-order hashes.
- Required exactly 14 committed epochs per run and finite losses, gradients, parameters, state diagnostics, and times.
- Validated the 9 selected best checkpoints; Schedule-Free checkpoints are saved at the optimizer `eval` x point.
- Reapplied the preregistered accuracy/close-band/NLL/SD/threshold selection rule in code and unit tests.
- Generated JSON, CSV, an auditable spreadsheet, and three plots; visually reviewed all plot and workbook renders.

## Selected recipes

- AdamW constant: `1e-3`
- AdamW cosine: `3e-3`
- AdamWScheduleFree: `5e-3`

Schedule-Free reached 90% validation accuracy in 2.00 epochs and 22.93 seconds on average. Cosine required 3.67 epochs and 42.32 seconds; constant AdamW required 4.00 epochs and 45.74 seconds. Schedule-Free and cosine were close in best accuracy, and cosine won the locked validation-only NLL tie-break. Test generalization is unknown.

## Immutable records

- E1 preregistration internal digest: `0e1276cceaa46486b0944e7046df5f94277cd00c0c3f9dddb1bd4042d18860bb`
- E1 selection-lock internal digest: `ed3fee84da370563889e1d19de3f67e21621a9710d219be73e4ea8f94d475dc8`
- `results/e1/selection.locked.json` is read-only and records `test_set_accessed=false`.

## Time ledger and next gate

The E1 matrix used about 1.48 hours of machine time; total project work is estimated at 5.0/30 hours, leaving about 25.0 hours. E2 will use Schedule-Free `5e-3` and constant AdamW `1e-3` without a BN-specific LR search. It must not start until the learner records or explicitly skips the E2 prediction required by the master learning protocol.
