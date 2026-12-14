# HanGuard 文档

复现论文主实验请从[论文版的复现步骤](https://github.com/HDURAIN/HanGuard/blob/paper-v1.0.1/README.md#复现步骤)开始。训练使用冻结的 Qwen3.5-4B，分别学习有害性二分类头和主要风险五分类头。两个任务共用一个数据包，无需准备历史模型权重或单独划分五分类数据。

| 目的 | 文档 |
|---|---|
| 下载数据、核对文件及样本数量 | [数据目录](../data/README.md) · [数据字段与划分](data.md) |
| 了解标签来源和质量控制方法 | [标注与复核](data_annotation_methodology.md) · [五类风险的定义](primary_category_standard_review.md) · [译文核验](translation_repair.md) |
| 对照论文中的指标和图表 | [实验索引](experiment_index.md) · [结果汇总](experiment_results_latest.md) · [主实验表格](../experiment_results/20261025_paper_ready/tables/) |
| 查阅补充研究 | [SIREN 对照方法](siren_same_backbone_20261105.md) · [对照结果](siren_same_backbone_results_20261105.md) · [字词扰动评测的公开范围](../data/safety_perturbation_test_20261104/README.md) |
| 阅读实现或运行测试 | [脚本说明](../scripts/hanguard/README.md) · [测试说明](../tests/README.md) |

[更新日志](CHANGELOG.md)记录了当前方案与数据构成。早期 LoRA 训练、推理接口及其评测记录保存在[历史版本](https://github.com/HDURAIN/HanGuard/tree/legacy-lora-20261019)中。
