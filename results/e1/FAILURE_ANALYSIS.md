# E1 Failure and Instability Analysis

## Selection rule outcome

E1 contained no crashed, non-finite, or threshold-missing run. The preregistered fallback therefore selected the run with the largest positive batch-loss jump:

- Run: `adamw_constant_lr0p003_seed2`
- Optimizer/LR: constant AdamW, `3e-3`
- Maximum positive batch-loss jump: `11.974548578262329`
- Maximum gradient L2 for the 3e-3 recipe: `68.08214569091797`
- Recipe mean best validation accuracy: `90.8933%`
- Selected constant-AdamW recipe accuracy at `1e-3`: `92.3200%`

## Interpretation

The upper constant-learning-rate candidate was finite but visibly less stable: it combined the largest batch-loss jump and gradient norm with worse mean validation accuracy. This is a useful failed recipe because it shows why equal search budgets matter—comparing every optimizer at one shared LR would confound optimizer behavior with LR suitability.

The evidence does not prove that learning rate alone caused the isolated spike. Batch composition, local curvature, and optimizer state can jointly affect a step. We therefore report the run and diagnostics without removing it, clipping it after the fact, or silently rerunning with a different setting.

## Reproducibility

The run JSON, epoch diagnostics, and checkpoint remain in the formal results. It contributes normally to its recipe summary and was not excluded from selection or plots. The official test set was not accessed during this analysis.
