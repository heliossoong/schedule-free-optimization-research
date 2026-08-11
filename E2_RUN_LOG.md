# E2 Formal Run and BatchNorm Calibration Log

## Authorization and lock

- 用户指令：`跳过预测，启动 E2`
- 预测状态：`skipped_by_user`；禁止事后补写
- 锁定配方：AdamWScheduleFree `5e-3`、AdamW constant negative control `1e-3`
- seeds：`0, 1, 2`；共 6 次 14-epoch 训练
- BN 条件：`direct`、`naive_recalibration`、`bn_only_recalibration`
- E2 manifest 内部 SHA256：`0fc0a0aa92655f79a9129863f8d37193a8190eb328181ef5d310aad909dcfb9a`
- E2 manifest 文件 SHA256：`bbffc2779045f564c8fdb88905e5fe6832a80ced4b774c6a6249a1935c78fb18`
- test 状态：`test_set_accessed=false`

E2 不做 BN 专用学习率搜索，因此 constant AdamW+BN 是独立负对照，不能用于宣布带 BN 模型间的优化器优胜。

## Preflight

- 30/30 tests passed。
- 合成 MPS BN 校准 smoke 通过。
- naive 路径：全模型 train，Dropout 激活。
- BN-only 路径：整体 eval、仅 BN train，Dropout 保持 eval。
- 两条路径均用 `torch.inference_mode()`，参数 hash 与非 BN buffer hash 保持不变。

## Launch

- 启动时间：2026-08-11 11:03:02 +08:00
- 设备：MPS；禁止 `PYTORCH_ENABLE_MPS_FALLBACK=1`
- 后台 PID：`7320`
- 日志：`results/e2/e2.log`
- 进度：`results/e2/progress.json`

## First heartbeat

Run `schedulefree_bn_lr0p005_seed0` 已提交 epoch 1：

| Metric | Value |
|---|---:|
| train-y NLL | 0.5779 |
| train-y accuracy | 79.65% |
| validation-x NLL | 0.2947 |
| validation-x accuracy | 89.02% |
| training throughput | 3,129 samples/s |

该 epoch 的 batch-order hash 与 E1/E2 锁定顺序一致，指标 finite、failure 为 null。heartbeat 只验证执行管线，不用于改变 checkpoint、配方或校准规则。

## Monitoring

```bash
.venv/bin/python scripts/check_e2_status.py
tail -n 40 results/e2/e2.log
```

训练结束后同一后台进程会自动进入校准阶段。每个 best checkpoint 从同一 x 点权重克隆三份，只允许 BN running buffers 因处理方式而不同；所有校准仅使用 55,000 个训练样本，随后评估固定 validation split。

## Completion

- 状态：completed；后台进程正常退出
- 训练：6/6 runs，84/84 epochs，0 failures
- 校准：6/6 checkpoints，18/18 condition evaluations
- 训练矩阵时间：1,611.6 秒（约 26 分 52 秒）
- 参数/非 BN buffer 配对：6/6 通过
- Dropout 模式：naive 6/6 为 train，BN-only 6/6 为 eval
- 校准样本：每个 recalibration condition 恰为 55,000
- test 状态：`test_set_accessed=false`

Schedule-Free 的 BN-only minus direct accuracy delta 为 `[-0.08, +0.14, +0.04]` 个百分点，平均 `+0.033`；NLL delta 平均 `+0.00280`。两者均未达到预注册门槛。constant AdamW 负对照同样未达到门槛。
