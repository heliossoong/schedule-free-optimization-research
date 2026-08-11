# E1 Formal Run Log

## Launch

- 启动时间：2026-08-11 00:36:20 +08:00
- 设备：MPS；禁止静默 CPU fallback
- 后台 PID：`53903`
- locked manifest 内部 SHA256：`0e1276cceaa46486b0944e7046df5f94277cd00c0c3f9dddb1bd4042d18860bb`
- locked manifest 文件 SHA256：`b444405a24683d69f9dac2102414fe8168ee33ba0463aaec2c4720da6e3352f7`
- 运行矩阵：27 runs；三个方法各 3 learning rates × 3 seeds；每次 14 epochs
- test 状态：`test_set_accessed=false`

## First heartbeat

第 1 个 run `adamw_constant_lr0p0003_seed0` 已原子提交 3 个 epoch，无 failure：

| Epoch | train throughput | validation accuracy | validation NLL |
|---:|---:|---:|---:|
| 1 | 4,215 samples/s | 85.74% | 0.3815 |
| 2 | 4,463 samples/s | 87.58% | 0.3293 |
| 3 | 4,704 samples/s | 89.04% | 0.3037 |

首个 heartbeat 只验证正式管线、MPS、finite 检查和 checkpoint 提交正常，不用于提前选择配方。运行过程保留所有失败与未达阈值记录。

## Monitoring

```bash
.venv/bin/python scripts/check_e1_status.py
tail -n 40 results/e1/e1.log
```

主进度文件为 `results/e1/progress.json`；每个 run 每 epoch 原子更新独立 JSON，并维护 x 点 best/latest checkpoint。

## Completion

- 完成时间：2026-08-11 02:05:11 +08:00
- 实测矩阵 wall-clock：约 5,331.4 秒（1 小时 28 分 51 秒）
- 完成量：27/27 runs，378/378 epoch observations
- finite/failure：全部 finite；0 failures；所有配方 3/3 seeds 达到 90% threshold
- test 状态：`test_set_accessed=false`

分析器逐 run 核对 locked manifest、配置 SHA256、split/initialization/batch-order hash 和 epoch 完整性，并校验 9 个入选 best checkpoints。Schedule-Free checkpoint 均记录 `optimizer_mode=eval` 且 `train_mode=false`。

预注册选择结果为 constant `1e-3`、cosine `3e-3`、Schedule-Free `5e-3`。只读选择锁为 `results/e1/selection.locked.json`，内部 SHA256 为 `ed3fee84da370563889e1d19de3f67e21621a9710d219be73e4ea8f94d475dc8`。E2 与 test 均未启动。
