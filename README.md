# Revisiting Schedule-Free Optimization under Strict Validation and BatchNorm Calibration

严格验证与 BatchNorm 校准下的 Schedule-Free Optimization 复现研究。

![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch 2.10](https://img.shields.io/badge/PyTorch-2.10-EE4C2C?logo=pytorch&logoColor=white)
![Tests](https://img.shields.io/badge/public%20tests-34%20passed%20%7C%201%20skipped-2ea44f)
![Status](https://img.shields.io/badge/status-results%20locked-6f42c1)

An experiment-first reproduction study of Schedule-Free AdamW on FashionMNIST, with strict test isolation, equal hyperparameter-search budgets, paired multi-seed runs, BatchNorm recalibration ablations, and hash-locked result artifacts.

Author: [@heliossoong](https://github.com/heliossoong)

## 项目状态

研究已完成。E1、E2 和一次性 FashionMNIST test 均有独立锁与哈希链；test 没有参与学习率、checkpoint、BN 处理或模型选择。最终结果记录：

- `test_results_used_for_selection=false`
- `selection_changed_after_test=false`
- 27/27 E1 runs、6/6 E2 runs、21/21 test evaluations 完成
- 原始完整 workspace 中 35/35 tests 通过；不含 checkpoint 的公开快照预期为 34 passed、1 skipped
- 所有正式指标 finite，0 个训练失败

最终结果锁的内部 SHA256 为 `8b3965e16afda3089d06383bf3d02708b414313f05fe6728589de6caafc14803`。

## 主要结论

| 方法 | 90% validation threshold | 完整训练时间 | Test accuracy | Test NLL |
|---|---:|---:|---:|---:|
| AdamW constant `1e-3` | 4.00 epochs / 45.74 s | 192.16 s | 91.820% ± 0.403 pp | 0.25034 ± 0.00342 |
| AdamW cosine `3e-3` | 3.67 epochs / 42.32 s | 194.14 s | **92.580% ± 0.092 pp** | 0.25056 ± 0.00564 |
| AdamWScheduleFree `5e-3` | **2.00 epochs / 22.93 s** | 193.08 s | 92.303% ± 0.172 pp | 0.25776 ± 0.03196 |

Schedule-Free 更快进入目标区间，但跑满 14 epochs 后没有 wall-clock 优势，最终 test accuracy 也低于 cosine 0.277 个百分点。E2 中，正确 BN 校准对 Schedule-Free 的 validation/test accuracy 平均影响分别为 `+0.033/-0.063` 个百分点，NLL 影响为 `+0.00280/+0.00559`，均低于预注册的实质效应门槛。

结论边界很清楚：本项目支持“Schedule-Free 在当前任务上更快达到预注册阈值”，不支持“Schedule-Free 在所有指标上优于带 scheduler 的 AdamW”。

## 结果图

### 学习曲线

![Selected optimizer learning curves](results/e1/figures/learning_curves.png)

### 达到阈值的速度与完整 wall-clock

![Threshold epoch and wall-clock comparison](results/e1/figures/threshold_wall_clock.png)

### BatchNorm 校准消融

![BatchNorm recalibration ablation](results/e2/figures/bn_calibration.png)

### 最终 test 对比

![Final test comparison](results/final_test/final_test_comparison.png)

## 相对官方示例的扩展

官方 MNIST 示例支持 MPS，也正确展示了 `optimizer.train()`/`optimizer.eval()`，但每个 epoch 直接评估官方 test split。本项目只把它用于环境与模式 smoke，正式研究改为：

- 从官方 training split 固定划分 55,000/5,000 train/validation；
- normalization 只由 55,000 个训练样本估计；
- 三种方法获得相同数量的学习率候选；
- 三个 paired seeds 共享初始化和 epoch batch order；
- 分开报告 threshold 速度、最佳 validation、NLL、最终 test 和完整 wall-clock；
- 从同一 checkpoint 克隆 direct/naive/BN-only 三种 BN 条件；
- test 在所有规则锁定后一次性消费，结果不能触发重选。

算法与上游版本说明见 [UPSTREAM.md](UPSTREAM.md)，完整研究论证见 [REPORT.md](REPORT.md)。

## 环境

本机验证环境：macOS arm64、Python 3.13.9、PyTorch 2.10.0、torchvision 0.25.0、Schedule-Free 1.4.1、MPS。上游固定到 commit `70785b53e778d0e872c0bbb75ff4ee54ee10c291`，许可证为 Apache-2.0。正式运行禁止静默 CPU fallback。

```bash
git clone https://github.com/heliossoong/schedule-free-optimization-research.git
cd schedule-free-optimization-research

python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pip install -e .
```

依赖已固定在 `requirements.txt` 和 `requirements-dev.txt`；本次 MPS 运行的完整环境快照见 `results/environment.json`。PyTorch 的安装方式可能随系统和加速后端不同，非 macOS/MPS 环境请先按 PyTorch 官方说明安装对应 wheel，再安装本项目。

## 快速核验

下面的命令不会再次访问 test：

```bash
# 单元与协议测试
.venv/bin/python -m pytest -q

# 查看 E1/E2 已完成状态
.venv/bin/python scripts/check_e1_status.py
.venv/bin/python scripts/check_e2_status.py

# 核验最终 manifest、结果表和 artifact hashes
.venv/bin/python scripts/verify_final_project.py
```

当前 workspace 已经存在 `results/final_test/consumption.json`，普通流程不会允许再次执行 test。这是设计行为，不是错误。

公开仓库不包含数据集或二进制 checkpoint，因此 `scripts/verify_final_project.py` 用于核验已发布的结果、锁和文档；需要从头重跑时，训练脚本会在本地重新下载 FashionMNIST 并生成新的 checkpoint。不要用公开结果目录覆盖新实验。

公开快照运行 `pytest` 的预期结果是 `34 passed, 1 skipped`。唯一跳过项会从 checkpoint 二进制重建 final-test 计划；它已在原始完整 workspace 中通过，但公开版按发布策略不分发这些权重文件。

## 从头复现实验的顺序

以下命令记录正式执行顺序。它们应在新的实验副本中运行，不能覆盖本项目已锁定的 `results/`。

```bash
# 1. 无数据 test 的基础 smoke
.venv/bin/python scripts/smoke_synthetic.py --device mps
.venv/bin/python scripts/smoke_mnist_train_val.py --device mps

# 2. 建立 FashionMNIST 55k/5k 协议
.venv/bin/python scripts/prepare_fashionmnist_protocol.py

# 3. 生成 E1 计划、核验后再执行
.venv/bin/python scripts/run_e1_search.py
# 正式运行历史命令：scripts/launch_e1.py --device mps

# 4. E1 分析与选择
.venv/bin/python scripts/analyze_e1.py

# 5. E2 MPS preflight、训练和三条件校准
.venv/bin/python scripts/smoke_e2_mps.py
# 正式运行历史命令：scripts/launch_e2.py --device mps
.venv/bin/python scripts/analyze_e2.py --device mps
```

正式 runner 会拒绝覆盖现有结果，也会拒绝与 locked manifest 不一致的代码或配置。若要做一轮独立 replication，应复制项目、清空新副本的输出目录并生成新的预注册锁；不要删除本研究的 consumption record 后重跑 test。

test 阶段的历史命令如下，仅用于审计执行记录，不应在当前 workspace 再次运行：

```bash
.venv/bin/python scripts/lock_final_test.py \
  --authorization '锁定并一次性评估 test'

env -u PYTORCH_ENABLE_MPS_FALLBACK \
  .venv/bin/python scripts/run_final_test.py --allow-test --device mps
```

## 数据与 checkpoint 纪律

- E1/E2 训练入口只加载 `FashionMNIST(train=True)`。
- 训练 split index、validation index、normalization、初始化和 batch order 均保存 SHA256。
- 每个 epoch 记录训练点 (y) 指标和评估点 (x) 的 train/validation 指标。
- Schedule-Free checkpoint 在 `optimizer.eval()` 的 (x) 点保存，同时保留恢复所需的 optimizer state。
- validation/test 都使用 `model.eval()` 和 `torch.inference_mode()`。
- BN-only 校准在 (x) 点进行，只使用训练数据；整体 model 保持 eval，仅 BN 层切到 train，Dropout 保持 eval。
- loss/NLL 按样本求和后除以样本总数，最后一个不等长 batch 不丢弃。

## 目录

- `src/sf_research/`：数据协议、模型、优化器模式、训练、checkpoint、BN 校准、指标和访问闸门。
- `configs/`：smoke、E1 与 E2 的固定配置。
- `tests/`：shape、finite、tiny overfit、数据隔离、checkpoint、optimizer mode、BN 校准和 final-test guard。
- `scripts/`：smoke、运行、状态检查、分析、锁定、绘图和最终核验。
- `results/preregistration/`：从 E1 到 final result 的只读 manifest 链。
- `results/e1/`：27-run 原始结果、checkpoint、CSV、工作簿和三张图。
- `results/e2/`：六次 BN 训练、18 个条件评估、配对 delta 和校准图。
- `results/final_test/`：21 项 test 指标、完整对比表、消费记录和最终图。

## 结果入口

- [REPORT.md](REPORT.md)：4–6 页论文式报告。
- [ADVISOR_BRIEF.md](ADVISOR_BRIEF.md)：一页导师摘要、两分钟陈述和追问回答。
- [complete_comparison.csv](results/final_test/complete_comparison.csv)：validation、速度、wall-clock 与 test 的完整表。
- [learning_curves.png](results/e1/figures/learning_curves.png)：三种入选配方的学习曲线。
- [threshold_wall_clock.png](results/e1/figures/threshold_wall_clock.png)：threshold epoch、threshold time 与完整训练时间。
- [bn_calibration.png](results/e2/figures/bn_calibration.png)：BN 校准前后 validation 对比。
- [final_test_comparison.png](results/final_test/final_test_comparison.png)：最终 test 对比。
- [FAILURE_ANALYSIS.md](results/e1/FAILURE_ANALYSIS.md)：最高学习率 constant AdamW 的不稳定案例。
- [LIMITATIONS.md](LIMITATIONS.md)：结论不能外推的范围。
- [REPRODUCIBILITY.md](REPRODUCIBILITY.md)：哈希链、数据协议与独立重跑边界。

## 复现、扩展与不可外推

本项目复现的是当前 pinned 官方实现的模式切换、checkpoint 和无外部 scheduler 训练行为，并没有复刻论文中的大规模 benchmark。严格数据隔离、公平搜索预算、paired seed、BN/Dropout 校准消融和一次性 test guard 都是本项目扩展。

结果不能直接外推到 Transformer、大规模视觉模型、长训练周期、CUDA、多机训练或不同 BN 使用方式。E2 没有重新搜索 BN 专用学习率，因此也不能拿 E2 的两组 accuracy 直接宣布某个优化器在 BN 网络上更优。

## Public release notes

为保持仓库轻量且避免分发训练数据，公开版有意排除了 `.venv/`、FashionMNIST 文件、PyTorch checkpoints、缓存和运行日志；源码、测试、配置、逐运行指标、CSV/JSON 汇总、图表与 manifest 哈希链全部保留。部分原始 JSON/CSV 中仍记录实验机器的绝对 checkpoint 路径，这是锁定运行产生的 provenance 字段；checkpoint 二进制本身不在仓库中，也不是只读结果审计所必需的。详见 `PUBLIC_RELEASE.md`。
