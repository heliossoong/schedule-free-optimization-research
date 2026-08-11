# Upstream and Extension Record

## 固定上游

- Repository: <https://github.com/facebookresearch/schedule_free>
- Audited commit: [`70785b53e778d0e872c0bbb75ff4ee54ee10c291`](https://github.com/facebookresearch/schedule_free/commit/70785b53e778d0e872c0bbb75ff4ee54ee10c291)
- Package version: `1.4.1`
- License: [Apache License 2.0](https://github.com/facebookresearch/schedule_free/blob/70785b53e778d0e872c0bbb75ff4ee54ee10c291/LICENSE)
- Paper: Aaron Defazio et al., *The Road Less Scheduled*, [arXiv:2405.15682v4](https://arxiv.org/html/2405.15682v4)
- Audited example: [official MNIST example](https://github.com/facebookresearch/schedule_free/blob/70785b53e778d0e872c0bbb75ff4ee54ee10c291/examples/mnist/main.py)

本项目不复制、修改或 vendoring 上游优化器源码。依赖安装固定到上述 commit，实验代码负责数据协议、模式切换、checkpoint、BN 校准、指标和锁文件。

## 论文与官方实现中的参数点

论文定义三组序列：

\[
y_t=(1-\beta)z_t+\beta x_t,\qquad
z_{t+1}=z_t-\gamma\nabla f(y_t),\qquad
x_{t+1}=(1-c_{t+1})x_t+c_{t+1}z_{t+1}.
\]

- `y_t` 是计算梯度的训练参数点；训练 forward 前调用 `optimizer.train()`。
- `z_t` 是基础优化器的更新点。
- `x_t` 是平均后的返回与评估参数点；validation、test 和保存最佳 checkpoint 前调用 `optimizer.eval()`。

当前高效实现保存 `z`，并让主参数缓冲区在 `y` 与 `x` 之间切换。checkpoint 同时保存 `model.state_dict()` 与 `optimizer.state_dict()`；恢复时先重建模型、优化器和 scheduler，再加载状态，继续训练前重新调用 `optimizer.train()`。

## 官方 caveat 与示例局限

- BN running mean/variance 在训练期间由 `y` 点产生，而最终评估使用 `x` 点。论文明确建议在评估前用训练数据重新估计 BN statistics。
- 官方 MNIST 示例已经支持 MPS，也正确展示了 optimizer train/eval 模式；但它每个 epoch 直接读取官方 test split。该做法适合演示，不适合本项目的模型选择协议。
- 官方 README 说明 v1.3 起 warmup 期间的 weight-decay 行为发生变化，并保留了 `AdamWScheduleFreePaper`。本项目评估当前 `AdamWScheduleFree`，不声称逐位复现早期论文实现。

## 哪些是复现，哪些是本项目扩展

| 类型 | 内容 |
|---|---|
| 论文/官方事实 | 三参数点解释、optimizer 模式切换、同时保存模型与优化器状态、BN statistics caveat、MPS 设备入口 |
| 本项目复现 | commit-pinned `AdamWScheduleFree` 在 MPS 上训练；与 AdamW constant/cosine 比较；验证 Schedule-Free 更快达到预注册阈值 |
| 本项目扩展 | 严格 train/validation/test 隔离；等学习率候选预算；配对初始化与 batch 顺序；多 seed；NLL、wall-clock 与状态成本；BN direct/naive/BN-only 配对消融；一次性 test guard 与哈希锁 |
| 不能外推 | 不能由 FashionMNIST 小 CNN 推断大模型普遍排名；不能把阈值速度等同于更好 NLL、最终泛化或更低完整训练成本；不能把低于门槛写成 BN 偏差为零 |

上游事实与版本记录来自上述固定论文、仓库及官方示例；变化中的 PyTorch MPS 行为以 [PyTorch MPS notes](https://docs.pytorch.org/docs/stable/notes/mps.html) 为准。
