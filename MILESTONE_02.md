# Milestone 02 — FashionMNIST 协议与正式 E1 前 Pilot

完成日期：2026-08-11  
状态：pilot 通过，等待最终 manifest lock；E1 正式训练未启动。

## 数据协议

- 数据源只构造 `FashionMNIST(train=True)`，用 split seed 0 将 60,000 个官方训练样本划分为 55,000/5,000。
- train indices SHA256：`47eba3e94df96937ae8c2b0670cdb80661bb866b6f9bab8de852ee68dc5a33a1`。
- validation indices SHA256：`a80ccd6c95a3aa08fcfb7a5a10ffc883344da48ec37ce605220f964cef14cb26`。
- 只用 55,000 个训练样本、float64 累计得到 mean `0.286323621566436`、std `0.3531512197356749`。
- torchvision 完整性检查所需的四个官方 gzip 均通过其声明的 MD5。test 原始文件在磁盘上，但没有构造 `train=False` dataset、迭代样本或计算指标。

## 发现并修复的问题

初版 batch seed 使用 `10000 + seed + epoch`，会让 `(seed=1, epoch=0)` 与 `(seed=0, epoch=1)` 使用相同排列。它不影响同一 seed 下的方法公平性，却降低多 seed 的独立性。正式运行前已改为每个 seed 独立的百万级命名空间，并重新生成 42 个 batch-order hash；测试确认无碰撞。

## Pilot 证据

唯一 pilot 配方是 Schedule-Free、lr `2.5e-3`、seed 0、无 BN。它保留正式配置的 14 epochs/6,020 total steps/301 warmup steps，但只执行 epoch 1，因此不能当作正式结果。

| 指标 | 实测 |
|---|---:|
| train-y NLL / accuracy | 0.6772 / 77.03% |
| train-eval-x NLL / accuracy | 0.2957 / 89.20% |
| validation-x NLL / accuracy | 0.3117 / 88.68% |
| 90% threshold | NA |
| 纯训练 / 端到端 | 30.89 s / 33.73 s |
| 训练吞吐量 | 1,780 samples/s |
| max / mean gradient L2 | 33.72 / 3.70 |
| parameter L2（y / x） | 22.77 / 22.68 |
| optimizer tensor state | 843,092 numel / 3,372,368 bytes |
| max positive batch-loss jump | 0.3311 |

所有 loss、梯度、参数和 optimizer state 均 finite；MPS 没有静默 CPU fallback。best/latest checkpoint 都在 `optimizer.eval()` 的 x 点保存。结果 JSON 明确记录 `run_kind=pilot`、`selectable_for_e1=false` 和 `test_set_accessed=false`。

## 时间账本与风险

线性外推单次 14-epoch 约 7.9 分钟，27 次约 3.5 小时。考虑连续运行热降频、进程启动和故障恢复，E1 预留 4–5 小时机器时间。项目累计人工预算约用 3.0/30 h，剩余约 27.0 h。

剩余风险主要是长时间 MPS 热降频、正式 run 中断和高学习率失败。运行器每 epoch 原子写 result JSON，用 pending checkpoint 提交后再原子晋升 latest，并单独维护 best；测试覆盖了提交中断后的恢复，失败不会被隐藏。若出现系统性 MPS 算子失败，应停止整个矩阵并在 manifest 修订中统一切换 CPU，不能让单一方法 fallback。

## 最终锁定前闸门

- 已生成 27 个互不重复的 E1 run spec：三个方法各 3 个学习率 × 3 seeds。
- 23/23 测试通过，包括 Schedule-Free/cosine checkpoint 恢复、数据协议篡改拒绝、无碰撞 sampler、截断正式 run 拒绝，以及 matrix/manifest hash 篡改拒绝。
- 当前 `manifest.draft.json` 仍为 `status=draft`、`formal_experiments_authorized=false`、`test_set_accessed=false`。
- 下一步只有在用户接受时间估计并明确授权后，才生成带 SHA256 的 locked manifest 并执行 `scripts/run_e1_search.py --execute`。
