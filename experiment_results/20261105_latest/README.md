# 最新实验结果（2026-11-05）

[实验结果总览](../../docs/experiment_results_latest.md)汇总当前有效的主消融、同骨干 SIREN、原生安全模型、MacBERT、六类扰动及补充对照。各结果的评价范围、种子和比较边界见总览。

- `tables/`：常规测试的逐种子、均值和 LaTeX 表。
- `perturbation/`：33 条结果流的六类扰动及配对指标。
- `supplementary/`：机制、容量、逐类别和效率等精选表。
- `catalog.csv`、`source_evidence.json`：实验目录和来源指纹。
- `metadata/`、`reports/`：数据元信息和独立审计记录。

三种子结果的标准差为样本标准差；原生模型为单次评测。扰动结果使用同一批原文的预测作为下降基准，五分类只覆盖其中已知风险类型的264条。扰动集经机器审查，未进行人工复核。完整文本语料、模型权重及大型特征缓存未随 Git 发布，复现训练需要另行取得。

从仓库根目录执行只读校验：

```bash
.venv-hanguard/bin/python scripts/hanguard/package_latest_experiment_results.py --verify
```
