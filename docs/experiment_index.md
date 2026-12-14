# 实验索引

[论文版复现步骤](https://github.com/HDURAIN/HanGuard/blob/paper-v1.0.1/README.md#复现步骤)覆盖冻结基座的主实验。运行后，可按任务、实验配置和随机种子核对本地结果。其他对照实验和字词扰动评测均单独开展，无需先运行这些实验。

## 主实验

| 需要核对的内容 | 公开材料 |
|---|---|
| 数据、模型和训练配置 | [实验协议](../experiment_results/20261022_clean_ablation/artifacts/outputs/hanguard_clean_ablation_20261022/protocol.json) |
| 四组消融实验的总体结果 | [汇总表](../experiment_results/20261025_paper_ready/tables/main_ablation.csv) · [逐次结果](../experiment_results/20261025_paper_ready/tables/seed_results.csv) · [配对差值](../experiment_results/20261025_paper_ready/tables/paired_deltas.csv) |
| 每一类的精确率、召回率和 F1 | [五分类结果](../experiment_results/20261025_paper_ready/tables/five_class_metrics.csv) |
| 全部实验配置及模型选择 | [主实验归档](../experiment_results/20261022_clean_ablation/) · [完整指标](../experiment_results/20261022_clean_ablation/artifacts/outputs/hanguard_clean_ablation_20261022/results.json) |

四组消融依次为基础 MLP（A）、MLP 加固定多层残差融合（B）、类别查询注意力聚合（C）及两种组件结合的完整模型（D）。每组使用随机种子 42、43、44 各训练一次。报告的结果为三次实验的均值和样本标准差。

二分类测试集含 8,350 条请求。五分类直接在 2,180 条有明确主类标签的有害请求上评估。部分补充结果还报告了二分类与五分类串联后的表现，该项评估包含 3,704 条请求，涵盖无害请求和有明确类别的有害请求。[数据范围说明](data.md)

## 补充实验

| 研究问题 | 公开材料与复现条件 |
|---|---|
| 原生安全模型在相同二分类测试集上表现如何？ | [Qwen3Guard-Gen-4B 评测](../experiment_results/20261025_qwen3guard_clean_test_v2/ORIGINAL_CAPABILITY_COMPARISON.md) · [指标](../experiment_results/20261025_qwen3guard_clean_test_v2/results.json)。另有[原生 SIREN-Qwen3-4B 结果](../experiment_results/20261026_siren_native/binary_comparison.csv)。重新评测需另备相应的模型权重。 |
| 更换特征聚合方式或基座后，结果如何变化？ | [池化对照](../experiment_results/20261025_paper_followups/pooling/) · [MacBERT 五分类](../experiment_results/20261025_paper_followups/external/)。前者复用主实验特征，后者需要 Chinese-MacBERT-base 权重。 |
| 各类别的错误分布和在线推理开销如何？ | [错误分析](../experiment_results/20261025_paper_followups/analysis/analysis_results.json) · [效率测量](../experiment_results/20261025_paper_followups/analysis/efficiency.csv)。测量包含基座前向计算，重新计时需要模型和分类头权重。 |
| 在相同的基座和数据划分下，与 SIREN 的差异有多大？ | [实验设计](siren_same_backbone_20261105.md) · [结果](siren_same_backbone_results_20261105.md) · [数值归档](../experiment_results/20261105_siren_same_backbone/)。归档提供源码快照和预测记录，未包含完整权重及特征缓存。 |
| 字词变化对分类结果有何影响？ | [评测范围](../data/safety_perturbation_test_20261104/README.md) · [各扰动条件的结果](../experiment_results/20261105_latest/perturbation/primary_mean_std.csv)。完整变体和逐条编辑记录尚未发布。 |

## 如何阅读原始实验记录

[论文实验稿](paper_experiments_20261025.md)和[补充材料](paper_supporting_evidence_20261025.md)保留实验归档时的内容，文件校验值见[论文材料清单](../experiment_results/20261025_paper_ready/manifest.json)。其中的 `outputs/` 路径指向原实验计算机的工作目录，公开仓库仅包含选定的归档文件。请通过上表查阅对应的协议、预测和统计结果。

不同日期的对照实验汇总见[结果说明](experiment_results_latest.md)和[数据表](../experiment_results/20261105_latest/)。早期 LoRA 方案的训练和评测保存在[历史版本](https://github.com/HDURAIN/HanGuard/tree/legacy-lora-20261019)中。
