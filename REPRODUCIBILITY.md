# Reproducibility and Audit Guide

本文档区分两件事：**核验本次已完成研究**与**独立重跑同一协议**。前者是只读审计，不会再次访问 test；后者必须在新的项目副本或输出目录中生成新的预注册与消费记录。

## 1. 已锁定研究的只读核验

在项目根目录执行：

```bash
.venv/bin/python -m pytest -q
.venv/bin/python scripts/verify_final_project.py
```

验收脚本只读取 JSON、CSV、图表和文档文件，检查哈希链、运行数量、样本数、finite 指标以及 test 没有用于选择。它不会导入或构造 `FashionMNIST(train=False)`。

预期关键输出：

- E1 `27/27` runs、每次 `14` epochs，共 `378` 条 epoch observations；
- E2 `6/6` runs、每次 `14` epochs，以及 `18/18` 条件评估；
- final test `21/21` evaluations，每项 `10,000` 样本；
- `test_results_used_for_selection=false`；
- `selection_changed_after_test=false`；
- final-results manifest digest 为 `8b3965e16afda3089d06383bf3d02708b414313f05fe6728589de6caafc14803`。

## 2. 锁与哈希链

| 阶段 | 文件 | 内部 SHA256 |
|---|---|---|
| E1 预注册 | `results/preregistration/manifest.locked.json` | `0e1276cceaa46486b0944e7046df5f94277cd00c0c3f9dddb1bd4042d18860bb` |
| E1 validation 选择 | `results/e1/selection.locked.json` | `ed3fee84da370563889e1d19de3f67e21621a9710d219be73e4ea8f94d475dc8` |
| E2 执行锁 | `results/preregistration/e2.locked.json` | `0fc0a0aa92655f79a9129863f8d37193a8190eb328181ef5d310aad909dcfb9a` |
| E2 分析锁 | `results/preregistration/e2_analysis.locked.json` | `ac4e3f47cfe496cbf7e09f75b5c1100e243b261cf7185c8da07570d3f23d908f` |
| final-test ready | `results/preregistration/final_test.ready.json` | `ccc33eca8150ad99f265f774d856f2267a91f6dd93e205d76cbc3074203415d9` |
| final-test 授权 | `results/preregistration/final_test.locked.json` | `ac5a9fcd04b0532c1e808ff31d2903858a409fa7dbd6d886d6ed115d727e46c0` |
| 最终结果 | `results/preregistration/final_results.locked.json` | `8b3965e16afda3089d06383bf3d02708b414313f05fe6728589de6caafc14803` |

最终结果锁自身的文件 SHA256 为 `3650a284450fd46b0d2208b3d14141ddf7cdc9edf1b2cfc5d0f10988be138ebd`。内部 SHA256 通过对除 `manifest_sha256` 字段以外的 canonical JSON 计算得到；文件 SHA256 则覆盖磁盘上的完整序列化内容。

## 3. 数据与随机性

- FashionMNIST 官方 training split 用 seed `0` 的 `torch.randperm` 固定切成 55,000 train 与 5,000 validation，二者索引不重叠。
- mean/std 仅从 55,000 train 样本以 float64 累计；validation/test 复用同一统计量。
- E1/E2 训练入口只允许 `train=True`。test 由独立入口在授权锁与 `--allow-test` 同时成立时构造一次。
- 每个 seed 共享一份 CPU 初始化 `state_dict`；epoch batch order 由 `(seed, epoch)` 独立生成并记录 hash。
- 正式运行禁用 `PYTORCH_ENABLE_MPS_FALLBACK`，避免个别算子静默回落 CPU 污染 wall-clock。

数据协议及其索引/统计量哈希见 `results/preregistration/fashionmnist_train_validation_protocol.json`。

## 4. 模式、checkpoint 与指标口径

- Schedule-Free 训练 forward 前进入 `optimizer.train()` 的 `y` 点；validation、test 和最佳 checkpoint 前进入 `optimizer.eval()` 的 `x` 点。
- checkpoint 同时保存 model、optimizer、scheduler、epoch、最佳指标、CPU/MPS RNG、sampler/config 状态；恢复后继续训练前再次调用 `optimizer.train()`。
- validation/test 使用 `model.eval()` 与 `torch.inference_mode()`。
- BN-only 校准在相同 `x` 点权重 clone 上执行；全模型保持 eval，只让 BN 层进入 train，Dropout 保持 eval，且只使用 55,000 train 样本。
- NLL/loss 均以 `reduction="sum"` 按样本累加后除以样本数；最后一个不等长 batch 保留。
- MPS 计时在区间前后同步。threshold time 只累计 train + validation；完整端到端时间另报。

## 5. 独立重跑

依赖版本与命令见 `README.md`。推荐复制整个项目到新目录，保留代码/config，但为实验建立新的 `results/`、预注册锁和 test consumption record。不要在当前 workspace 做以下操作：

- 删除 `results/final_test/consumption.json` 后再次 test；
- 覆盖任何 `*.locked.json`；
- 用已经看到的 test 结果调整学习率、epoch、阈值或 BN 规则；
- 把新运行写入本研究原始结果目录。

E1 之后为了支持 E2 与最终审计，项目代码增加了新模块和 guard，因此早期 E1 锁会有意检测到当前实现快照与当时快照不同。**审计本次研究**应以锁内登记的 artifact hash 和 `scripts/verify_final_project.py` 为准；**从头复现**应在新副本中用当前代码建立一套新的锁，而不是试图复用原始 E1 授权。

## 6. 结果与报告入口

- 完整数值表：`results/final_test/complete_comparison.csv`
- E1 全网格：`results/e1/tables/runs.csv`、`results/e1/tables/recipe_summary.csv`
- BN 配对 delta：`results/e2/tables/paired_deltas.csv`
- test 原始行：`results/final_test/results.json`、`results/final_test/test_metrics.csv`
- 曲线与图表：`results/e1/figures/`、`results/e2/figures/`、`results/final_test/`
- 研究报告：`REPORT.md`
- 导师摘要与口头陈述：`ADVISOR_BRIEF.md`
- 失败分析：`results/e1/FAILURE_ANALYSIS.md`
- 结论边界：`LIMITATIONS.md`
