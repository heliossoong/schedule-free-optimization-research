# Limitations and Scope

本项目回答的是一个受控的小规模问题，不是对 Schedule-Free 的普遍排名。下列限制同时构成结论边界。

1. **任务与模型单一。** 实验只有 FashionMNIST 和约 42 万参数的小型 CNN；不能外推到 Transformer、大规模视觉模型、生成模型或更长训练周期。
2. **统计功效有限。** 三个配对 seed 足以展示均值、标准差和方向一致性，但不足以支撑强显著性主张。BN 结论采用预注册的实际意义门槛，不把小样本包装成假精确的显著性检验。
3. **搜索网格有限。** 每种方法只有三个学习率候选，保证了预算公平，却不代表找到各自的全局最优超参数。AdamW constant/cosine 与 Schedule-Free 的候选尺度不同，这是方法适配，而不是穷尽搜索。
4. **E2 不是新的优化器竞赛。** AdamW+BN 和 Schedule-Free+BN 直接继承 E1 入选学习率，没有搜索 BN 专用学习率。因此 E2 只能解释相同 checkpoint 权重下 BN statistics 的影响，不能据此宣布某个带 BN 的优化器更优。
5. **BN 效应可能依赖架构。** 本项目只在两层卷积 BN 上重估一次完整训练集的 running statistics。更深的 BN 网络、数据增强、不同校准 batch size、域偏移或小校准集可能给出不同结果。
6. **未超过门槛不等于效应为零。** Schedule-Free 的 BN-only 校准在 validation/test 上都未达到 `0.20 pp` accuracy 或 `0.01` NLL 门槛，只能表述为“本设置下未观察到具有实际意义的偏差”。
7. **硬件结论依赖实现。** wall-clock 来自一台 MacBook Air M4 的 PyTorch MPS 后端；它包含数据加载、模式切换和当前算子实现，不能当作跨 CUDA、CPU 或其他版本的纯算法复杂度。
8. **当前实现不是所有历史版本。** 实验固定 `schedulefree` 1.4.1、commit `70785b5…` 的 `AdamWScheduleFree`。官方自 v1.3 起调整过 warmup 期间的 weight-decay 行为，因此这里不宣称逐位复现论文早期代码。
9. **阈值速度不是总训练成本。** 90% validation accuracy 能衡量快速进入目标区间，但所有方法仍跑满 14 epochs；因此 Schedule-Free 的 time-to-threshold 优势没有转化为本协议下更低的完整端到端时间。
10. **配方选择对接近边界有一定敏感性。** Schedule-Free `5e-3` 与 `2.5e-3` 的平均最佳 validation accuracy 相差约 0.1067 个百分点，只略高于 `0.10 pp` 的接近门槛。为避免掩盖这种机械边界效应，完整学习率网格和失败运行均保留在结果中。
11. **test 只支持确认，不支持再选择。** 21 项 test 评估在所有规则锁定后一次性完成。即使 test 排名不同，也不能回头调整学习率、checkpoint、BN 处理或叙事；独立复现应使用新的输出目录和新的锁文件。
