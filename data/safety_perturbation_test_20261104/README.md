# 中文安全字词扰动评测

**复现论文主实验时可跳过本目录。** 扰动样本仅供鲁棒性评测，未参与训练、模型选择或阈值确定。

## 已公开的材料

| 材料 | 内容 |
|---|---|
| [实验方案](original/protocol.json) · [数据覆盖情况](original/coverage.json) | 抽样范围、扰动条件和样本分布 |
| [原始清单](original/manifest.json) · [核验摘要](original/verification_summary.json) | 原实验文件的校验值、结构检查及集合间隔离检查 |
| [各扰动条件的评测结果](../../experiment_results/20261105_latest/perturbation/primary_mean_std.csv) · [六类扰动的均值](../../experiment_results/20261105_latest/perturbation/six_condition_mean_std.csv) | 同一原文子集上的对照结果及扰动后表现 |
| [SIREN 对照结果](../../docs/siren_same_backbone_results_20261105.md) | 相同基座和数据划分下的对比 |

实验从主实验测试集抽取有害、无害请求各 500 条，分别进行同音同调字替换、拼音首字母替换、形近异音字替换、词内分隔、无声调全拼和汉字拆分。每条原文独立生成 6 个变体，共 6,000 条。五分类评估使用其中有明确主类标签的 264 条有害原文及对应变体。变体仅经机器审核。

## 复现限制

当前仓库与 v1.0.0 数据包均未提供完整的扰动样本、逐条编辑决定和审核记录。读者可核对已发布的数值结果，尚无法仅凭这些文件重新构建测试集或完整重跑专项评测。

[原始说明](original/README.md)保留了生成数据时的操作记录，其内容与原始清单中的 SHA-256 校验值对应。文中列出的 `build_safety_perturbation_dataset.py`、`audit_safety_perturbation_dataset.py` 和 `test_safety_perturbation_dataset.py` 未随代码发布，无需执行相关命令。

## 原始材料

[`original/`](original/) 按原文件名保留协议、审核摘要、说明和清单。清单记录了当时使用的全部文件，其中只有部分元数据已公开。清单中的 `README.md` 对应 `original/README.md`。如要核查原始文件，路径均相对于 `original/`。
