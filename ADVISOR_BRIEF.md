# 给老师的一页项目摘要

## 研究问题

我复现并扩展了 Schedule-Free AdamW，想确认一件具体的事：在严格隔离 test、给每种方法相同调参预算的条件下，它更快达到目标验证准确率，是否也意味着更好的概率质量与最终泛化；它在训练参数点 `y` 和评估参数点 `x` 间切换时，BatchNorm running statistics 的错配又会造成多大影响。

## 我实际做了什么

- 固定 FashionMNIST 的 55,000/5,000 train/validation 划分，normalization 只由 train 估计；所有配方锁定后才一次性读取 test。
- 比较 AdamW constant、AdamW + cosine 与 AdamWScheduleFree。每种方法都是 3 个学习率 × 3 个配对 seed × 14 epochs，共 27 次 E1 训练。
- 固定初始化、逐 epoch 样本顺序、模型、batch size、weight decay、指标口径和 checkpoint 规则；记录准确率、NLL、达到 90% 的速度、wall-clock、梯度/参数范数和异常训练。
- 另做 6 次带 BN 的训练，在完全相同权重下比较 stale BN statistics、Dropout 开启的朴素重估和仅 BN 更新的正确重估。
- 建立只读预注册、选择锁、一次性 test guard、checkpoint 恢复测试和最终结果哈希。完整测试为 35/35 通过。

## 核心结果

| 方法 | 入选 LR | 最佳 val acc | val NLL | 达到 90% | test acc | test NLL |
|---|---:|---:|---:|---:|---:|---:|
| AdamW constant | `1e-3` | 92.32% | 0.2276 | 4.00 epoch / 45.74 s | 91.820 ± 0.403% | 0.2503 ± 0.0034 |
| AdamW cosine | `3e-3` | 92.90% | **0.2186** | 3.67 epoch / 42.32 s | **92.580 ± 0.092%** | 0.2506 ± 0.0056 |
| AdamWScheduleFree | `5e-3` | **92.93%** | 0.2247 | **2.00 epoch / 22.93 s** | 92.303 ± 0.172% | 0.2578 ± 0.0320 |

Schedule-Free 到达 90% 验证准确率比 cosine 快 45.8%，比 constant 快 49.9%，但三者跑满 14 epochs 的端到端时间都约为 192–194 秒。它与 cosine 的最佳验证准确率只差 0.03 个百分点，落入预注册的“接近”区间；cosine 因验证 NLL 更低而按规则入选。test 没有改变这一结论。换句话说，Schedule-Free 在这个设置里更快进入目标区间，但没有在所有质量指标上占优。

BN-only 重校准对 Schedule-Free 的验证准确率平均只改变 +0.033 个百分点，test 准确率改变 −0.063 个百分点；NLL 变化也低于预注册的 0.01 门槛。结果说明官方 caveat 在工程上确实需要处理，但在这组小型 CNN 实验里，没有观察到足以改变结论的 BN 偏差。它不等于证明更深网络或更强分布漂移下偏差为零。

最高学习率的 constant AdamW 出现了项目中最明显的异常：seed 2 的最大单 batch loss 正向跳变为 11.97，配方最大梯度范数为 68.08，平均验证准确率只有 90.89%。这次异常运行被完整保留，说明搜索上界已经进入明显不稳定区域。

## 两分钟中文陈述

我做的是一个边界比较清楚的 Schedule-Free 优化复现项目。官方示例每个 epoch 都会看 MNIST test，我把协议改成了 FashionMNIST 的固定 train/validation 划分，所有学习率、checkpoint 和分析规则锁定以后，才一次性读取 test。

主实验比较 AdamW constant、AdamW cosine 和 AdamWScheduleFree。三种方法使用同一个 CNN、相同初始化与 batch 顺序，每种都有三个学习率候选和三个 seed。结果是 Schedule-Free 平均 2 个 epoch、22.9 秒就达到 90% 验证准确率，比 cosine 快约 46%。不过跑满 14 个 epoch以后，三者的总成本几乎一样；Schedule-Free 和 cosine 的最佳验证准确率也基本持平。按照事先规定的规则，因为 cosine 的验证 NLL 更低，最终选择仍然是 cosine。一次性 test 评估没有改变选择。

我还针对论文提到的 BatchNorm caveat 做了配对消融：固定同一份权重，只替换 BN running statistics，并把 Dropout 是否开启单独控制。正确重校准带来的平均变化没有超过预注册门槛，所以在这套小模型上，BN 错配没有改变主结论。我的结论不是 Schedule-Free 全面优于 AdamW，而是它能更快进入目标准确率区间，但速度、最佳验证质量、概率质量和最终泛化必须分开评价。

## 老师可能追问的三个问题

1. **为什么三种优化器不强行使用同一个学习率？**  学习率尺度与更新规则有关，同一个数值并不代表同等适配。这里控制的是调参预算：每种方法三个预注册候选、相同 seed 和相同训练预算，再按同一验证规则选配方。
2. **Schedule-Free 验证准确率稍高，为什么最后还是 cosine？**  两者只差 0.03 个百分点，处在预注册的 0.10 个百分点接近区间，因此进入第二层规则比较 NLL；cosine 的验证 NLL 更低。test 只用于最终报告，从未参与这一步选择。
3. **BN 重校准没有改善指标，这个消融还有价值吗？**  有。校准前后的 BN buffer hash 确实改变，naive 与 BN-only 的轨迹也不同，说明 caveat 和 Dropout 混杂真实存在；只是配对效应在本实验范围内低于实际意义门槛。结论应写成“未观察到足以改变结论的偏差”，而不是“BN 校准无用”。
