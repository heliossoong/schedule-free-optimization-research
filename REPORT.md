# Revisiting Schedule-Free Optimization under Strict Validation and BatchNorm Calibration

## Abstract

Schedule-Free optimization removes the need for a conventional learning-rate decay schedule by separating the parameters used for gradient evaluation from an averaged parameter point used for evaluation. This project revisits the method under a protocol designed to prevent test leakage and to distinguish early optimization speed from validation quality, probability quality, final generalization, and wall-clock cost. On FashionMNIST, a 421,546-parameter CNN without BatchNorm was trained with constant AdamW, cosine-decayed AdamW, and AdamW Schedule-Free. Each method received three learning-rate candidates and three paired seeds, for 27 runs of 14 epochs. Schedule-Free reached 90% validation accuracy in 2.00 epochs and 22.93 seconds on average, compared with 3.67 epochs and 42.32 seconds for cosine AdamW and 4.00 epochs and 45.74 seconds for constant AdamW. Its best mean validation accuracy, 92.93%, was only 0.03 percentage points above cosine and fell inside the preregistered close band; cosine had lower checkpoint validation NLL and remained the locked validation-preferred recipe. On the one-time official test evaluation, cosine obtained the highest mean accuracy at 92.58%, versus 92.30% for Schedule-Free. A separate six-run BatchNorm ablation compared direct evaluation, naive recalibration with active Dropout, and correct BN-only recalibration from identical checkpoint weights. Schedule-Free BN-only recalibration changed validation accuracy by +0.033 percentage points and test accuracy by -0.063 points on average; its NLL changes were also below the registered practical-effect threshold. The results support a narrow conclusion: Schedule-Free entered the target accuracy region earlier on this task, but that speed did not imply better final accuracy, NLL, or full-budget cost, and the observed BatchNorm-statistics effect was small.

## Research Questions

The study separates three questions that are easy to conflate when only a final accuracy number is reported.

- **RQ1 — Optimization speed.** Under equal epoch budgets, model architecture, data, and learning-rate candidate counts, does AdamW Schedule-Free reach 90% validation accuracy earlier than constant or cosine AdamW?
- **RQ2 — Quality and generalization.** Does faster threshold attainment imply a higher best validation accuracy, lower NLL, better final test accuracy, or lower wall-clock cost?
- **RQ3 — BatchNorm calibration.** Do running statistics accumulated at the Schedule-Free training point bias evaluation at the averaged parameter point, and does train-only recalibration change the conclusion?

The upstream paper and implementation motivate RQ3, but the exact three-condition calibration experiment, strict split protocol, and practical-effect rule are extensions introduced in this project.

## Method

### Schedule-Free parameter points

The paper defines three parameter sequences. Gradients are evaluated at the training point (y_t), the base optimizer updates (z_t), and the averaged point (x_t) is returned for evaluation:

\[
y_t=(1-\beta)z_t+\beta x_t, \qquad
z_{t+1}=z_t-\gamma\nabla f(y_t), \qquad
x_{t+1}=(1-c_{t+1})x_t+c_{t+1}z_{t+1}.
\]

The current implementation stores an efficient representation and switches the model's parameter buffers between training and evaluation states. Every training epoch therefore calls `optimizer.train()` before the first forward pass. Validation, test evaluation, and checkpoint saving call `optimizer.eval()` so that Schedule-Free metrics refer to (x_t), not (y_t). A checkpoint contains both model and optimizer state; resumed training re-enters optimizer train mode before computing another gradient. These behaviors were tested independently and rechecked in every formal checkpoint.

### Model

E1 used a small CNN without BatchNorm:

`Conv(1,32,3) → ReLU → MaxPool → Dropout2d(0.10) → Conv(32,64,3) → ReLU → MaxPool → Linear(3136,128) → ReLU → Dropout(0.30) → Linear(128,10)`.

Both convolutions used padding 1 and no bias. The model has 421,546 trainable parameters and maps `[N,1,28,28]` inputs to `[N,10]` logits. E2 inserted a corresponding `BatchNorm2d` layer after each convolution and changed no other architectural component. Keeping BN out of E1 prevents optimizer and architecture changes from being interpreted as one causal effect.

### Optimizers

E1 compared:

1. AdamW with a constant learning rate.
2. AdamW with 301 steps of linear warmup followed by per-step cosine decay to zero.
3. `AdamWScheduleFree` with 301 internal warmup steps and no external scheduler.

All methods used weight decay 0.01, betas `(0.9, 0.999)`, epsilon `1e-8`, `foreach=False`, batch size 128, and 14 epochs. Gradient clipping was disabled. The upper-level comparison is not “one shared learning rate”; it is an equal search-budget comparison. Constant and cosine AdamW each received `{3e-4, 1e-3, 3e-3}`, while Schedule-Free received `{1e-3, 2.5e-3, 5e-3}` based on the registered upstream-informed range.

## Experimental Protocol

### Data isolation

Only the official FashionMNIST training split was available during training and model selection. A fixed `torch.randperm` with split seed 0 partitioned its 60,000 examples into 55,000 training and 5,000 validation examples. The index SHA256 values are stored in the preregistration manifest. Channel mean `0.28632362` and standard deviation `0.35315122` were accumulated in float64 from the 55,000 training examples only; validation and test reused those values.

The official test dataset was not constructed during E1, E2, learning-rate selection, checkpoint selection, BN-rule selection, or plotting. After all those artifacts were hashed, a separate manifest locked 21 evaluations and required both an explicit user authorization and `--allow-test`. Before test construction, the runner reproduced all BN-only states from training data and checked their hashes. A consumption record was then created, the test split was evaluated once, and the ordinary workflow became non-repeatable.

### Pairing and metrics

Seeds 0, 1, and 2 were paired across methods. Within each seed, all E1 methods started from the same CPU initialization state and used the same independently generated epoch permutation. E2 used a separately hashed BN initialization, again shared within seed. Each epoch retained the final unequal batch. NLL was accumulated with `reduction="sum"` and divided by the exact sample count rather than averaging batch means.

Formal runs recorded train-point loss and accuracy, evaluation-point train metrics, validation loss and accuracy, pre-update global gradient L2 norm, parameter L2 norm, optimizer state tensor count and bytes, non-tensor scalar count, maximum positive batch-loss jump, finite checks, synchronized MPS timing, and throughput. Time-to-threshold accumulated pure training plus validation time; full end-to-end time also included train-set diagnostics and checkpoint I/O.

### Selection and effect rules

For each optimizer family, the learning rate with the highest mean best validation accuracy was selected. Candidates within 0.10 percentage points of the maximum entered a close band and were resolved by mean checkpoint validation NLL, accuracy sample SD, threshold reach count, threshold epoch, and threshold time. A single-seed checkpoint was selected by highest validation accuracy, then lowest NLL, then earlier epoch. Test metrics were prohibited from changing any selection.

The BatchNorm ablation cloned each best checkpoint into `direct`, `naive_recalibration`, and `bn_only_recalibration` conditions. Both recalibration paths reset BN statistics and used all 55,000 training examples in fixed order with cumulative averaging under `torch.inference_mode()`. Naive recalibration set the full model to train mode; BN-only recalibration kept the model and Dropout in eval mode and switched only BN layers to train. A material effect required all three seeds to agree in direction and an average absolute change of at least 0.20 accuracy points or 0.01 NLL. With only three seeds, the project reports paired effects and does not claim a conventional significance test.

## Results

### E1: fair optimizer comparison without BatchNorm

| Method | Selected LR | Best validation accuracy | Validation NLL | Threshold epoch | Threshold time | Full e2e time |
|---|---:|---:|---:|---:|---:|---:|
| AdamW constant | 1e-3 | 92.32% ± 0.16 pp | 0.2276 | 4.00 ± 1.00 | 45.74 ± 11.47 s | 192.16 ± 2.51 s |
| AdamW cosine | 3e-3 | 92.90% ± 0.03 pp | **0.2186** | 3.67 ± 0.58 | 42.32 ± 6.45 s | 194.14 ± 0.52 s |
| AdamW Schedule-Free | 5e-3 | **92.93% ± 0.17 pp** | 0.2247 | **2.00 ± 0.00** | **22.93 ± 0.38 s** | 193.08 ± 0.46 s |

All selected recipes reached 90% in all three seeds. Schedule-Free reduced mean time-to-threshold by 45.8% relative to cosine and 49.9% relative to constant AdamW. The advantage was consistent in epoch units: all three Schedule-Free seeds crossed the threshold at epoch 2.

This early lead did not translate into a lower full-budget cost. All three selected recipes finished within a two-second range around 193 seconds. Training throughput was also similar: approximately 4,929 samples/s for constant AdamW, 4,869 for cosine, and 4,900 for Schedule-Free. The observed speedup therefore describes when a target becomes available, not a cheaper 14-epoch run unless a threshold-based stopping policy is actually used.

Schedule-Free's best validation accuracy exceeded cosine by only 0.033 percentage points, which placed both recipes inside the registered close band. Cosine then won the NLL tie-break and became the immutable validation-preferred recipe. Accuracy and probability quality had already diverged before test access.

### Final test generalization

| Method | Mean test accuracy ± SD | Mean test NLL ± SD |
|---|---:|---:|
| AdamW constant | 91.820% ± 0.403 pp | 0.25034 ± 0.00342 |
| AdamW cosine | **92.580% ± 0.092 pp** | 0.25056 ± 0.00564 |
| AdamW Schedule-Free | 92.303% ± 0.172 pp | 0.25776 ± 0.03196 |

Cosine achieved the highest mean test accuracy, 0.277 percentage points above Schedule-Free. This supplies the missing part of RQ2: the method that reached the validation threshold fastest was not the method with the best final test accuracy. Constant AdamW's mean test NLL was numerically 0.00022 below cosine, far smaller than the across-seed variation and irrelevant to the frozen selection rule.

Schedule-Free showed a notably larger test-NLL SD. Seed 0 produced NLL 0.29455, compared with 0.23685 and 0.24189 for seeds 1 and 2, even though its test accuracy remained 92.36%. This is a probability-quality anomaly rather than a non-finite training failure. It remains in every aggregate and is a useful example of why accuracy alone does not describe a classifier's confidence behavior.

## Ablations

### E2 validation results

| Optimizer | BN treatment | Validation accuracy | Validation NLL |
|---|---|---:|---:|
| Schedule-Free | Direct | 93.380% ± 0.197 pp | 0.21384 ± 0.00573 |
| Schedule-Free | Naive | 93.413% ± 0.231 pp | 0.21366 ± 0.00660 |
| Schedule-Free | BN-only | 93.413% ± 0.283 pp | 0.21664 ± 0.00711 |
| AdamW constant control | Direct | 92.547% ± 0.306 pp | 0.20898 ± 0.00269 |
| AdamW constant control | BN-only | 92.613% ± 0.331 pp | 0.21071 ± 0.00258 |

For Schedule-Free, BN-only minus direct validation accuracy deltas were -0.08, +0.14, and +0.04 percentage points, so the mean +0.033-point change did not have three-seed direction agreement. NLL increased in all three seeds by 0.00280 on average, below the 0.01 threshold. Constant AdamW likewise failed both material-effect thresholds. Naive and BN-only calibration produced different BN hashes in every checkpoint, confirming that active Dropout changed the calibration trajectory, but the validation difference remained small.

### E2 final test deltas

Schedule-Free BN-only recalibration changed mean test accuracy from 92.673% to 92.610%, a -0.063-point delta, and NLL from 0.24821 to 0.25380, a +0.00559 delta. Accuracy decreased in all three seeds by 0.09, 0.09, and 0.01 points; NLL increased by 0.00482, 0.00574, and 0.00622. The constant control changed by +0.010 accuracy points and +0.00330 NLL. Both optimizers remained below the registered magnitude thresholds on test, so the test stage did not overturn the validation-stage RQ3 conclusion.

Because E2 reused E1 learning rates without a BN-specific search, its optimizer-level accuracy difference is not evidence that Schedule-Free is the better optimizer for BN models. E2 answers a within-checkpoint statistics question.

## Failure and Stability Analysis

No formal run crashed or became non-finite. The preregistered fallback selected the largest positive batch-loss jump as the instability case: constant AdamW at `3e-3`, seed 2. Its maximum positive batch-loss jump was 11.97, and the 3e-3 constant recipe reached a maximum gradient L2 norm of 68.08. That recipe's mean best validation accuracy was only 90.89%, below the selected constant recipe's 92.32%.

The run was not removed, clipped after the fact, or rerun with a friendlier setting. It demonstrates why equal tuning budgets are more defensible than comparing every optimizer at one shared learning rate. The evidence is compatible with an overly aggressive constant learning rate, but it does not isolate learning rate as the sole cause of one batch-level spike.

## Discussion

RQ1 has a positive but narrow answer. Schedule-Free reached the registered target earlier on this dataset and model. The result is meaningful for early stopping or limited-time training, provided that the stopping metric and its validation cost are part of the deployment protocol.

RQ2 shows why “faster” needs a definition. Schedule-Free led on threshold epoch and threshold time, was practically tied with cosine on best validation accuracy, lost the validation NLL tie-break, had no full-budget wall-clock advantage, and finished below cosine on mean test accuracy. No single optimizer won every column. The strongest supported statement is that Schedule-Free accelerated entry into the target region; “Schedule-Free is universally better than AdamW with a scheduler” is not supported.

RQ3 also requires restraint. The upstream caveat is real at the implementation level: training and evaluation use different parameter points, and naive versus BN-only recalibration generated different running-statistics hashes. On this shallow CNN, however, the paired metric changes stayed below the practical thresholds on both validation and test. A control optimizer also shifted slightly after recalibration. The data therefore do not justify attributing every BN-statistics change to the Schedule-Free (y/x) split.

## What Is Reproduced and What Is New

The project reproduces the current official optimizer's train/eval mode semantics, x-point checkpoint behavior, checkpoint restoration, MPS execution, and the qualitative claim that Schedule-Free can train effectively without an external scheduler. The MNIST program is an engineering smoke test rather than a claimed reproduction of the official example's reported number, because this project deliberately replaces its per-epoch test evaluation with a training-split validation protocol.

The strict 55,000/5,000/test separation, equal learning-rate candidate counts, paired initialization and batch ordering, threshold-time accounting, optimizer-state diagnostics, three-way BN calibration, Dropout control, practical-effect rule, and one-time test consumption are project extensions. The final claims describe those extensions and do not present them as results stated by the paper or repository.

## Limitations

The experiment covers one small CNN, FashionMNIST, three seeds, 14 epochs, a finite learning-rate grid, and one Apple MPS software stack. It does not establish behavior for Transformers, large vision models, long schedules, heavy augmentation, distributed training, or CUDA kernels. Three seeds support paired inspection and sample SD but not strong inferential claims. The Schedule-Free `5e-3` and `2.5e-3` validation accuracies were separated by only 0.1067 percentage points, just outside the 0.10-point close band, so the exact preregistered boundary influenced recipe selection.

The E2 control was not retuned for BN. BN recalibration used a single full-training-set cumulative-average protocol; different batch sizes, augmentation, distribution shift, or deeper networks may amplify the effect. Wall-clock values include current MPS kernels, Python overhead, train diagnostics, and checkpoint behavior and should not be interpreted as hardware-independent algorithmic complexity. The current official `AdamWScheduleFree` also differs in warmup and weight-decay behavior from earlier paper-oriented code, so this is a reproduction of the pinned current implementation rather than a bitwise reconstruction of every historical experiment.

## Reproducibility

The audited environment is macOS arm64, Python 3.13.9, PyTorch 2.10.0, torchvision 0.25.0, Schedule-Free 1.4.1 from upstream commit `70785b53e778d0e872c0bbb75ff4ee54ee10c291`, NumPy 2.3.5, matplotlib 3.10.6, and pytest 8.4.2. Silent MPS CPU fallback was disabled.

E1 completed 27 runs and 378 epoch observations; E2 completed six runs, 84 epochs, and 18 condition evaluations. The final test completed 21 locked evaluations of exactly 10,000 samples each. Thirty-five tests cover data isolation, shapes, finite state, unequal-batch aggregation, deterministic initialization and ordering, optimizer modes, checkpoint recovery, BN buffer isolation, Dropout calibration mode, and final-test access guards.

The manifest chain records the preregistration, E1 selection, E2 execution, E2 analysis, final-test authorization, consumption record, and final result artifacts. The final-results internal SHA256 is `8b3965e16afda3089d06383bf3d02708b414313f05fe6728589de6caafc14803`. The one-time test record states `test_results_used_for_selection=false` and `selection_changed_after_test=false`. Commands and artifact locations are indexed in `README.md` and `REPRODUCIBILITY.md`.
