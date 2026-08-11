# PROJECT PLAN

## 研究问题

- RQ1：相同 epoch、模型、数据和学习率候选预算下，AdamWScheduleFree 是否比 AdamW constant 和 AdamW + cosine 更快达到 90% validation accuracy？
- RQ2：达到阈值更快是否同时意味着更高的最佳验证准确率、更低 NLL 或更好的最终泛化？
- RQ3：Schedule-Free 在训练点 `y` 与评估点 `x` 间切换时，BatchNorm running statistics 会造成多大评估偏差？正确重校准后结论是否变化？

## 里程碑与时间账本

| 里程碑 | 预算 | 状态 |
|---|---:|---|
| 上游、环境和协议核验 | 0.5 h | 完成 |
| M1：骨架、环境、核心接口、测试、两个 smoke | 3.0 h | 完成（实际累计账本约 1.5 h） |
| M2：正式训练实现审查、pilot、manifest 锁定 | 5.5 h | 完成并锁定 |
| M3：E1 运行与分析 | 8.0 h | 完成；27/27 runs、分析与选择锁均通过 |
| M4：E2 运行与分析 | 5.0 h | 完成；6/6 训练与 18/18 条件评估通过 |
| M5：最终 test 与结果锁 | 6.0 h | 完成；21/21 评估、图表与结果锁均通过 |
| M6：报告、复现说明与导师材料 | 包含在 M5 | 完成；文档与只读验收入口已锁 |
| 风险缓冲 | 2.0 h | 未使用 |

总预算 30 h。用户已于 2026-08-11 确认预注册并明确跳过 E1 预测；manifest 原样记录 `skipped_by_user`，禁止补写事后预测。

用户于 2026-08-11 回复“跳过预测，启动 E2”；E2 独立只读锁原样记录 `skipped_by_user`，同样禁止补写事后预测。E2 manifest 内部 SHA256 为 `0fc0a0aa92655f79a9129863f8d37193a8190eb328181ef5d310aad909dcfb9a`。

M3 完成后的估算账本为已用约 5.0 h、剩余约 25.0 h。E1 27 次运行实测矩阵时间 5,331.4 秒（约 1.48 h），明显低于原先 4–5 h 的机器时间风险估计；分析、可视化、工作簿和文档计入人工时间。未使用风险缓冲。

M4 完成后的估算账本为已用约 7.0 h、剩余约 23.0 h。E2 六次训练矩阵实测 1,611.6 秒（约 26.9 分钟），校准与汇总随后正常完成；未使用风险缓冲。

最终 test 准备完成后的估算账本为已用约 7.5 h、剩余约 22.5 h。测试入口、21 项 checkpoint 清单、一次性 consumption guard 和 5 项 final-test 专用测试均已建立。

项目交付完成后的估算账本为已用约 9.0 h、剩余约 21.0 h。E1 矩阵机器时间约 1.48 h，E2 矩阵约 26.9 min；一次性 test 在 checkpoint 预检完成后约 11 s。剩余预算不是通过减少 seed、隐藏失败运行或提前查看 test 获得，风险缓冲未动用。

## 硬性数据协议

1. FashionMNIST 只从官方 training split 生成 55,000/5,000 划分，split seed 为 0。
2. normalization 只由 55,000 个训练样本以 float64 汇总估计。
3. E1/E2 训练、调参、checkpoint 和分析规则锁定前，代码不得构造或迭代 FashionMNIST test dataset。
4. 所有按 epoch 指标按样本聚合，不对 batch mean 再做无权平均。
5. test 结果永不参与学习率、epoch、模型、BN 处理或 checkpoint 选择。

## M1 验收标准

- commit-pinned Schedule-Free 在 MPS 上完成 synthetic train/eval/checkpoint smoke。
- MNIST smoke 只使用官方 training split 派生的 train/validation 子集。
- 单元测试覆盖 shape/finite、拆分、批次汇总、固定顺序、Schedule-Free 模式、checkpoint 恢复、BN-only 校准和 tiny-batch overfit。
- 生成带环境、上游、矩阵和 test 状态的 draft manifest。
- 不启动 E1/E2 正式长实验。

验收结果（2026-08-11）：15/15 单元测试通过；合成 MPS smoke 与 MNIST training-split-only smoke 均通过；正式实验授权仍为 false。

## M2 验收状态

- FashionMNIST 55,000/5,000 split 与 train-only normalization 已生成可验证 artifact。
- 三个 seed 的初始化 hash 和 42 个 `(seed, epoch)` batch-order hash 已预生成；修复了旧种子公式可能产生的跨 seed/epoch 碰撞。
- 单次运行器记录 `train_y`、`train_eval_x`、`validation_x`、梯度/参数/state、threshold 和分项时间；用原子 JSON 与 pending-checkpoint 晋升协议保存 best/latest 的 x 点 checkpoint。
- 27-run E1 plan 已生成；每个方法恰有 3 个学习率 × 3 seeds。`--execute` 受 locked manifest、manifest SHA256、matrix SHA256 和显式授权四重保护。
- 1-epoch FashionMNIST MPS pilot 通过且不可进入 E1。23/23 测试通过；正式实验仍未启动。

用户已于 2026-08-11 明确授权“锁定并启动 E1”。只读 locked manifest 的内部 SHA256 为 `0e1276cceaa46486b0944e7046df5f94277cd00c0c3f9dddb1bd4042d18860bb`。锁定后不得再根据正式 validation 改学习率网格、阈值、warmup、epoch 或选择规则。

## M3 验收状态

- 27/27 runs 均完成 14 epochs，共 378 条 epoch observations；全部指标 finite，failure 列表为空。
- 每个 run 的配置 hash、split hash、初始化 hash和 14 个 batch-order hash 均与 locked manifest/run plan 一致。
- 三个优化器各自按预注册字典序规则选出一个配方；9 个对应 best checkpoint 已校验，Schedule-Free checkpoint 均处于 `optimizer.eval()` 的 x 点。
- 选择结果写入只读 `results/e1/selection.locked.json`，内部 SHA256 为 `ed3fee84da370563889e1d19de3f67e21621a9710d219be73e4ea8f94d475dc8`；`test_set_accessed=false`。
- E1 表格、工作簿、三张图和异常案例分析已生成。E2 学习率固定继承 Schedule-Free `5e-3` 与 AdamW constant `1e-3`；开始 E2 前不得根据 BN 结果重新搜索。

## M4 验收状态

- `configs/e2_preregistered.json` 固定六次训练和 direct / naive / BN-only 三种校准条件。
- E2 plan 和 manifest 已设为只读；逐配置验证 E1 selection 来源、BN 初始化、数据 split、batch order 和实现文件 hash。
- 锁前 30/30 测试通过；合成 MPS preflight 验证 naive 路径激活 Dropout、BN-only 路径保持 Dropout 为 eval，且两者均不改变参数或非 BN buffers。
- 正式进程于 2026-08-11 11:03:02 +08:00 启动并正常完成；训练矩阵耗时 1,611.6 秒。
- 6/6 runs、84/84 epochs 和 18/18 条件评估完成；全部 finite，0 failures，test 状态仍为 false。
- 每个条件使用同一 checkpoint 权重；参数和非 BN buffer hash 全部配对通过。naive 路径 6/6 激活 Dropout，BN-only 路径 6/6 保持 Dropout 为 eval，每次校准恰使用 55,000 个训练样本。
- Schedule-Free BN-only minus direct 的平均 accuracy/NLL delta 为 +0.033 个百分点 / +0.00280；未达到预注册实质效应门槛。constant AdamW 对照也未达到。

## M5 test-ready 状态

- E2 分析锁内部 SHA256：`ac4e3f47cfe496cbf7e09f75b5c1100e243b261cf7185c8da07570d3f23d908f`。
- final-test ready manifest 内部 SHA256：`ccc33eca8150ad99f265f774d856f2267a91f6dd93e205d76cbc3074203415d9`。
- 计划固定 21 个评估：E1 三方法 × 三 seeds；E2 两方法 × 三 seeds × direct/BN-only。
- 35/35 tests 通过。ready manifest 在 `allow_test=True` 下仍被 guard 拒绝，因为它不是用户授权锁。
- 用户明确授权后，`results/preregistration/final_test.locked.json` 以只读形式锁定一次性 test 计划；内部 SHA256 为 `ac5a9fcd04b0532c1e808ff31d2903858a409fa7dbd6d886d6ed115d727e46c0`。

## M5/M6 最终验收状态

- 一次性 test 完成 21/21 项评估，每项 10,000 个样本，全部 finite；`test_results_used_for_selection=false`，`selection_changed_after_test=false`。
- E1 最终 test 中，cosine accuracy 为 `92.580 ± 0.092%`，Schedule-Free 为 `92.303 ± 0.172%`，constant 为 `91.820 ± 0.403%`。test 没有改变 validation-only 选择。
- E2 的 Schedule-Free BN-only minus direct test delta 为 `-0.063 pp` accuracy / `+0.00559` NLL，未达到预注册实质效应门槛。
- 最终结果锁位于 `results/preregistration/final_results.locked.json`，内部 SHA256 为 `8b3965e16afda3089d06383bf3d02708b414313f05fe6728589de6caafc14803`，文件 SHA256 为 `3650a284450fd46b0d2208b3d14141ddf7cdc9edf1b2cfc5d0f10988be138ebd`。
- `REPORT.md`、`README.md`、`ADVISOR_BRIEF.md`、`LIMITATIONS.md`、`UPSTREAM.md` 与 `REPRODUCIBILITY.md` 构成最终研究交付；只读验收脚本不会构造或迭代 test dataset。
- 完整测试仍为 35/35 通过。后续若做独立复现，必须使用新输出目录和新锁，不能删除当前 consumption record 后重跑。
