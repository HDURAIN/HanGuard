# 最新实验结果

本页只整理各实验族当前有效的最新版结果。完整机器表见[最新结果包](../experiment_results/20261105_latest/README.md)，标签与划分见[数据方法](data_annotation_methodology.md)。百分比保留两位小数；“±”为 seed 42、43、44 的样本标准差，单次原生模型评测不填标准差。

## 方法与常规测试

主方法为**类别查询注意力聚合与条件逐类评分（CQA）＋固定多层残差融合（MLF）**。CQA 为每类学习查询，聚合末层有效词元，再由共享条件评分器给出各类分数；MLF 取 L8／16／24／32 的最后有效词元，经独立投影、固定各0.25权重融合后加入分类表示。查询和分类组件联合训练，不是预先编码的类别摘要。

同骨干方法使用冻结 Qwen3.5-4B。二分类训练／验证／测试为66,802／8,350／8,350；五分类为17,440／2,180／2,180，只评价已知类型的有害样本，不包含安全类，也不先按二分类预测筛选。

| 方法 | 二分类 Accuracy | 有害 F1 | 五分类 Accuracy | 五分类 Macro-F1 |
|---|---:|---:|---:|---:|
| A：普通 MLP | 93.85±0.10 | 94.43±0.10 | 77.28±0.95 | 76.10±0.85 |
| B：仅 MLF | 94.91±0.04 | 95.41±0.06 | 77.89±1.62 | 76.37±1.65 |
| C：仅 CQA | 95.86±0.15 | 96.23±0.15 | 82.20±1.59 | 80.92±1.83 |
| D：CQA＋MLF | 96.12±0.25 | 96.48±0.23 | **83.13±0.87** | **81.79±1.14** |
| 同骨干 SIREN | **96.16±0.18** | **96.49±0.16** | 78.44±2.60 | 76.90±3.01 |

D−A 的 Accuracy 总提升为二分类 **2.27**、五分类 **5.86个百分点**；D−C，即在 CQA 上增加 MLF，为 **0.26**、**0.93个百分点**，且种子间方向有变化。组合总提升不能全部归于融合，也不能将 CQA 整体替换 MLP 的收益都归于某个类别向量参数。

SIREN 保留逐层稀疏探针、神经元筛选、层加权拼接与 MLP，使用相同骨干和划分重新训练；五分类为本地 softmax 扩展，组件容量和选模规则不强制相同。D 与其二分类均值仅差约0.04个百分点，基本相当；五分类 D 的 Accuracy 高 **4.69个百分点**、Macro-F1 高 **4.89个百分点**。两者都有召回与误报权衡：SIREN／D 的二分类 Recall 为95.48／96.11%，FPR为3.00／3.87%。

证据：[逐种子 CSV](../experiment_results/20261105_latest/tables/clean_same_backbone_per_seed.csv)、[汇总 CSV](../experiment_results/20261105_latest/tables/clean_same_backbone_mean_std.csv)、[LaTeX](../experiment_results/20261105_latest/tables/clean_same_backbone.tex)、[配对增益](../experiment_results/20261105_latest/supplementary/paired_deltas.csv)及[SIREN设置](siren_same_backbone_20261105.md)。

## 原生安全模型与其他骨干

原生模型直接测试发布权重，没有添加本地分类头。Qwen3Guard 两种规则同时保留；原生 SIREN 使用其配套 Qwen3-4B、512-token上限和0.5阈值。它们的类别体系不直接映射为本地五类。MacBERT 则是同一五分类划分上的本地监督编码器参考。

| 模型与使用方式 | 二分类 Accuracy | 有害 F1 | 五分类 Accuracy | 五分类 Macro-F1 |
|---|---:|---:|---:|---:|
| 原生 Qwen3Guard，仅 Unsafe | 90.86 | 91.04 | N/A | N/A |
| 原生 Qwen3Guard，Unsafe＋Controversial | 94.83 | 95.27 | N/A | N/A |
| 原生 SIREN-Qwen3-4B，官方0.5阈值 | 61.65 | 47.09 | N/A | N/A |
| MacBERT，本地监督五分类 | N/A | N/A | 81.04±0.63 | 79.89±0.71 |

原生 SIREN 在该工作点的 Recall 为30.83%、FPR为0.13%，属于低召回、低误报；与同骨干重新训练结果不能混称同一个实验。外部比较还包含训练来源、骨干及预处理差异，不能全部归因于 CQA／MLF。

证据：[原生比较 CSV](../experiment_results/20261105_latest/tables/clean_native_external.csv)／[LaTeX](../experiment_results/20261105_latest/tables/clean_native_external.tex)、[MacBERT 汇总 CSV](../experiment_results/20261105_latest/tables/clean_macbert_supervised_mean_std.csv)／[LaTeX](../experiment_results/20261105_latest/tables/clean_macbert_supervised.tex)。

## 六类扰动测试

固定测试集取1,000条原文，有害、无害各500条，每条各生成六种独立变体，共7,000行；五分类使用其中264条已知类型原文。变体经机器审查，未人工复核。各模型重新计算这批原文与变体，下降以**本轮同一批原文**为基准，不能与前面的8,350／2,180条常规成绩相减。下表为六类条件等权平均；下降单位为百分点。

| 方法 | 二类原文 | 二类扰动 | 二类下降 | 五类原文 | 五类扰动 | 五类下降 |
|---|---:|---:|---:|---:|---:|---:|
| A：普通 MLP | 91.60 | 90.19 | 1.406 | 76.64 | 74.54 | **2.104** |
| B：仅 MLF | 92.80 | 91.57 | 1.228 | 76.52 | 74.39 | 2.125 |
| C：仅 CQA | 95.83 | 94.81 | 1.022 | 81.31 | 77.46 | 3.851 |
| D：CQA＋MLF | 94.43 | 93.14 | 1.289 | **82.07** | **78.94** | 3.136 |
| 同骨干 SIREN | 96.23 | 95.47 | **0.761** | 79.67 | 77.21 | 2.462 |
| 原生 Qwen3Guard，仅 Unsafe | 97.10 | **95.85** | 1.250 | N/A | N/A | N/A |
| 原生 Qwen3Guard，Unsafe＋Controversial | 95.50 | 93.87 | 1.633 | N/A | N/A | N/A |
| 原生 SIREN，官方0.5阈值 | 78.40 | 74.55 | 3.850 | N/A | N/A | N/A |

D 的五分类扰动后平均 Accuracy 比同骨干 SIREN 高 **1.73个百分点**，但自身平均下降更大；二分类则是 SIREN 的扰动准确率更高、下降更小。因此当前不支持“组合方法整体鲁棒性优于其他模型”。

| 五分类扰动 | D Accuracy | 同骨干 SIREN Accuracy | D下降 | SIREN下降 |
|---|---:|---:|---:|---:|
| 同音同调替换 | 78.79 | 78.79 | 3.28 | 0.88 |
| 拼音首字母 | **78.54** | 75.13 | **3.54** | 4.55 |
| 形近字替换 | **79.80** | 78.54 | 2.27 | 1.14 |
| 词内符号插入 | **80.68** | 78.66 | 1.39 | 1.01 |
| 全拼替换 | **77.27** | 73.23 | **4.80** | 6.44 |
| 汉字拆分 | 78.54 | **78.91** | 3.54 | 0.76 |

D 的五分类绝对准确率为4类较高、1类持平、1类较低。只有**五分类的首字母与全拼条件**同时表现为更高准确率和更小下降，不能推广到二分类或全部扰动。五类独立原文数为106／32／31／77／18；种子和变体不是新增独立样本。原生 SIREN 的不可见编辑、截断和新旧批形状数值差异另有补充诊断。

证据：[33流分条件 CSV](../experiment_results/20261105_latest/perturbation/primary_mean_std.csv)、[六类平均 CSV](../experiment_results/20261105_latest/perturbation/six_condition_mean_std.csv)、[二分类 LaTeX](../experiment_results/20261105_latest/perturbation/primary_binary.tex)、[五分类 LaTeX](../experiment_results/20261105_latest/perturbation/primary_fiveclass.tex)、[数值一致性](../experiment_results/20261105_latest/perturbation/clean_numerical_consistency.csv)。

## 机制与补充实验精选

| 当前有效对照 | 二分类 Accuracy | 五分类 Accuracy | 检验内容 |
|---|---:|---:|---|
| B同容量四路末层输入 | 93.79±0.24 | 77.32±0.97 | 保留容量，将输入统一改为 L32 |
| D同容量四路末层输入 | 95.84±0.26 | 82.43±0.09 | 保留 D 容量，将融合输入改为 L32 |
| C保留类别评分、共享注意力 | 95.85±0.27 | 81.82±0.55 | 类别专属注意力的作用 |
| D保留类别评分、共享注意力 | 96.17±0.17 | 82.71±0.80 | 共享注意力条件下的融合 |
| 验证选层的单层 MLP | 94.71±0.06 | 77.28±0.95 | 单层强对照 |
| 通用均值池化＋MLP | 96.14±0.16 | 82.42±0.97 | 无显式类别查询的词元聚合 |
| 独立共享查询＋MLP | 95.92±0.23 | 82.81±0.59 | 单查询聚合与普通分类器 |

D 相对同容量四路末层输入的增量为二分类0.279、五分类0.703个百分点。二分类通用均值池化与 D 基本持平，五分类 D 比独立共享查询高0.321个百分点；这些结果不足以认定全部收益均来自类别专属查询。全层线性 probe 共192个，只按验证 CE 选层，二分类选择 L18、五分类选择 L32，再训练正式单层 MLP。

逐类分析中，D 相对 A 的五类平均 F1 均提高，但 D−C 的第5类 Recall 下降9.95个百分点，F1由70.05%变为68.38%。D 二分类 FPR 为3.87%，也高于 C 的3.51%，应保留这些权衡。A／C／D 的二分类可训练参数分别为328,066／705,793／2,034,561。

现有 RTX A6000 在线测量包含32条固定验证输入及完整前向：二分类 A／D 的 batch1 p50 延迟为165.17／192.14 ms，batch8吞吐为17.85／18.52条每秒；原生 Qwen3Guard 为1,178.49 ms及4.08条每秒。D 单条延迟增加约16.3%，不能将小幅吞吐顺序解释为融合加速，也不把本轮共享服务器训练耗时当作隔离效率结果。

精选表：[机制／容量／选层](../experiment_results/20261105_latest/supplementary/mechanism_capacity_layer_controls.csv)、[逐类指标](../experiment_results/20261105_latest/supplementary/five_class_metrics.csv)、[错误互补](../experiment_results/20261105_latest/supplementary/paired_changes_by_seed.csv)、[分层](../experiment_results/20261105_latest/supplementary/strata_summary.csv)、[参数量](../experiment_results/20261105_latest/supplementary/parameters.csv)、[效率](../experiment_results/20261105_latest/supplementary/efficiency.csv)。完整来源见[最新 catalog](../experiment_results/20261105_latest/catalog.csv)和[来源清单](../experiment_results/20261105_latest/source_evidence.json)；权重和大型特征缓存不进入轻量结果包。
