# Milestone 06 — Final Research Package

## 状态

完成。该里程碑只整理和核验已锁定结果，没有再次构造或迭代 FashionMNIST test dataset，也没有更改任何配方或 checkpoint 选择。

## 交付

- 4–6 页论文式 `REPORT.md`；
- 完整复现入口与命令 `README.md`；
- 上游版本、许可证及复现/扩展边界 `UPSTREAM.md`；
- 一页导师摘要、两分钟中文陈述和三个追问回答 `ADVISOR_BRIEF.md`；
- 结论边界 `LIMITATIONS.md`；
- manifest 哈希链、数据/随机性协议与独立复现说明 `REPRODUCIBILITY.md`；
- 完整 CSV/JSON、学习曲线、threshold/wall-clock 图、BN 校准图、最终 test 图与失败案例分析；
- 不加载数据集的只读验收脚本 `scripts/verify_final_project.py`。

## 最终研究判断

Schedule-Free 在本任务中显著更快达到预注册的 90% validation threshold，但这项优势没有自动转化为更低的完整训练时间、更低 NLL 或更高最终 test accuracy。正确 BN 重校准没有产生超过预注册实际意义门槛的配对变化，因此没有改变主结论。结论只适用于固定的软件版本、FashionMNIST、小型 CNN、三个 seed 与有限学习率网格。
