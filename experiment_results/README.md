# 论文实验结果

先查阅[实验索引](../docs/experiment_index.md)或[主消融结果表](20261025_paper_ready/tables/main_ablation.csv)。下列目录保存实验完成时的原始记录。每项指标的适用范围以对应协议和测试集为准。

| 研究内容 | 公开结果 |
|---|---|
| 主实验 | [训练协议、模型选择及各次预测](20261022_clean_ablation/) · [各随机种子结果](20261025_paper_ready/tables/seed_results.csv) |
| 论文表格 | [四组消融、逐类指标和补充对照](20261025_paper_ready/) |
| 其他分类器与计算开销 | [池化对照、MacBERT、错误分析和效率测量](20261025_paper_followups/) |
| 原生安全模型对照 | [Qwen3Guard-Gen-4B](20261025_qwen3guard_clean_test_v2/) · [SIREN-Qwen3-4B](20261026_siren_native/) |
| 同一基座上的方法对照 | [冻结 Qwen3.5-4B 的 SIREN 实验](20261105_siren_same_backbone/) |
| 汇总与鲁棒性 | [常规测试与字词扰动评测汇总](20261105_latest/) · [扰动集发布范围](../data/safety_perturbation_test_20261104/README.md) |

## 如何验证

在仓库根目录运行 `python scripts/hanguard/verify_results.py` 核对各目录的文件及文档哈希。另可用 `python scripts/hanguard/package_clean_ablation_results.py --verify` 核对主实验源码快照和原始登记信息。校验只确认文件与清单的一致性。

归档中的源码快照保留了当时的文件名、依赖和运行记录，供核对原实验使用。部分记录引用了实验服务器的 `outputs/`、模型或缓存路径。运行新版请使用[论文版复现步骤](https://github.com/HDURAIN/HanGuard/blob/paper-v1.0.1/README.md#复现步骤)和[当前脚本](../scripts/hanguard/README.md)。本地重跑结果写入 `outputs/`。

早期实验、已被替代的对照和失败记录见[历史版本](../archive/README.md)。
