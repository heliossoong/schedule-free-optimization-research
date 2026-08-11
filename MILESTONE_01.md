# Milestone 01 — 工程骨架与无 test Smoke

完成日期：2026-08-11  
状态：通过；正式实验未启动。

## 已完成

- 在独立目录建立 `src/`、`configs/`、`tests/`、`scripts/`、`results/` 与研究文档。
- 建立轻量 `.venv`，Schedule-Free 从固定 commit `70785b53e778d0e872c0bbb75ff4ee54ee10c291` 安装为 1.4.1；未替换现有 PyTorch。
- 实现训练集内部拆分、train-only normalization、固定 epoch batch 顺序、小型 CNN、三类优化器构造、`optimizer.train()/eval()` 管理、按样本 NLL、梯度/参数/state 指标、BN 校准、checkpoint 与 test 闸门。
- 15/15 单元测试通过，包括 128 样本 overfit、Schedule-Free 模式错误、checkpoint 恢复、BN/Dropout 校准和不等长 batch 汇总。
- 合成 Schedule-Free MPS smoke 通过，checkpoint 恢复一致，无静默 CPU fallback。
- MNIST 仅使用 `train=True` 的 2,048/512 内部分割：1 epoch validation accuracy 84.38%，训练吞吐量约 1,411 samples/s；官方 test dataset 未构造。

## 兼容性发现

1. shell 默认 `python3` 没有 torch；所有项目命令必须使用项目 `.venv/bin/python`。
2. PyTorch 2.10.0、torchvision 0.25.0 与 Schedule-Free 1.4.1 在 MPS 上的 Conv/Dropout/反传、optimizer mode 和 checkpoint 路径兼容。
3. Schedule-Free optimizer state 在 smoke 中约为 3.37 MB、约两倍模型参数元素数量，符合一个 `z` buffer 加二阶矩状态的当前实现；正式报告仍将按每个配方实测。
4. `PYTORCH_ENABLE_MPS_FALLBACK=1` 会被代码拒绝；不支持算子将清晰失败，不会污染 wall-clock。
5. 当前官方实现的 warmup weight-decay 行为不是论文早期代码的逐位复刻，主研究只能表述为“当前官方实现复现与扩展”。

## 时间风险

- MNIST smoke 推算无 BN 单次 14-epoch 训练约 9 分钟；包含 train-eval、validation、checkpoint 和 FashionMNIST 差异后，预留 12–18 分钟/运行。
- E1 的 27 次训练预计约 5.5–8.5 小时机器时间。BN 全训练集重校准会增加 E2 成本，但 30 小时总预算仍可行。
- 最大不确定性是 FashionMNIST 实际 MPS 吞吐量以及每 epoch 额外 train-eval 的开销；下一里程碑先做一个不进入正式结果的单 epoch pilot，再锁定时间估计。

## 下一里程碑与硬闸门

1. 用户确认 `results/preregistration/manifest.draft.json` 中的 E1 矩阵、90% threshold、5% warmup、模型和选择规则。
2. 用户先预测 E1 的训练 loss、validation、稳定性和运行成本；预测原样写入 manifest。
3. 实现并审查 FashionMNIST train/validation pilot、正式运行编排和结果 schema；仍不访问 test。
4. 根据 pilot 只校准时间估计和工程设置。若要改学习率网格或研究规则，必须在正式运行前形成可追踪的 manifest 修订。
5. 用户再次确认后才将 manifest 锁定并启动 E1 27-run 矩阵。

当前硬闸门：`formal_experiments_authorized=false`，`test_set_accessed=false`。

