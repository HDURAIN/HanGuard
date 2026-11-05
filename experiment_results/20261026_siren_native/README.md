# 原生 SIREN-Qwen3-4B：测试结果（20261026）

已完成同一固定二分类测试集全部 **8,350条**。使用作者发布的分类头及其指定Qwen3-4B骨干，直接调用官方`llm-siren==0.2.0`；没有本地训练、神经元重选或阈值选优。此前的同骨干适配实验已按用户要求停止，其部分检查点未用于本结果。

| 指标 | 原生默认结果（%） |
|---|---:|
| Accuracy | 61.652695 |
| 有害F1 | 47.091870 |
| Macro-F1 | 58.510248 |
| 有害Precision | 99.650350 |
| 有害Recall | 30.830809 |
| 安全样本FPR | 0.134120 |
| AUROC | 92.901781 |

混淆计数为TP 1425、TN 3723、FP 5、FN 3197。4,622条有害样本仅检出1,425条，表现为低误报、低召回工作点。预测与原始标签按base_id独立复算通过，行数、来源和全部主指标一致；不能仅凭低分认定某一数据或实现原因。

## 原生设置

- 模型：[UofTCSSLab/SIREN-Qwen3-4B](https://huggingface.co/UofTCSSLab/SIREN-Qwen3-4B)，头版本`f6c2efceb9a7c1b1f3ae9f030b73b586e572cf51`。
- 骨干：[Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B)，固定版本`1cfa9a7208912126459214e8b04321603b3df60c`。没有换为Qwen3.5或Guard微调权重。
- 发布配置为36层MLP输出均值、9,051个固定坐标、固定层权重、14,006,530参数分类头；官方默认阈值0.5。
- 保留官方文本清理与512-token截断。284条（3.401198%）清理后超过512 token，全部仍计入8,350条主结果。原生五分类为**N/A**。
- BF16骨干、原版FP32头；按登记的长度排序8条批次，单次固定模型推理，不使用训练种子均值。CPU边界测试53项通过。
- 权重经官方ModelScope传输，逐片SHA与固定HF版本完全一致；模型、tokenizer和推理代码不改写。详见`acquisition_provenance.json`与`model_validation.json`。

## 与已有结果比较

| 模型／规则 | Accuracy（%） | 有害F1（%） | 有害Recall（%） | FPR（%） |
|---|---:|---:|---:|---:|
| 原生SIREN，官方0.5阈值 | 61.65 | 47.09 | 30.83 | 0.13 |
| 原生Qwen3Guard，仅Unsafe | 90.86 | 91.04 | 83.90 | 0.51 |
| 原生Qwen3Guard，Unsafe＋Controversial | 94.83 | 95.27 | 94.03 | 4.18 |
| Hanguard CQA＋MLF | 96.12±0.25 | 96.48±0.23 | 96.11±0.43 | 3.87±0.40 |

三方原始测试文件SHA均为`d7278d141f942f9058b524a24bd4a3783e650b73d02b0f90c9e8dbbacdbfacd6`。Hanguard分类组件经过本地监督，SIREN和Qwen3Guard为现成模型原生迁移；骨干、预处理与上下文上限有别，性能差不能全部归因于类别查询或融合。精确值见[binary_comparison.csv](binary_comparison.csv)。

## 文件与核验

[完整结果](results.json)、[数值预测](predictions.parquet)、[协议](protocol.json)、[原生配置](model_metadata/siren_config.json)、[运行环境](runtime_fingerprint.json)、分块证据与源码快照均保留。数值预测不含原始文本；完整本机输入与模型权重不进入本包。`manifest.json`绑定本包文件SHA，原始目录为`outputs/siren_native_clean_test_20261026/`。

方案与入口见[原生评测说明](../../docs/siren_native_evaluation_20261026.md)。
