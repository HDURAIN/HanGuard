# 数据目录

复现主实验只需下载 [HanGuard Dataset v1.0.0](https://github.com/HDURAIN/HanGuard/releases/tag/dataset-v1.0.0)，按[论文版说明](https://github.com/HDURAIN/HanGuard/blob/paper-v1.0.1/README.md#复现步骤)校验后在仓库根目录解压。训练脚本直接读取下列三个文件。

| 文件 | 二分类样本数 | 其中用于五分类的样本数 |
|---|---:|---:|
| `three_source_remediated_20261012/train.parquet` | 66,802 | 17,440 |
| `three_source_remediated_20261012/validation.parquet` | 8,350 | 2,180 |
| `three_source_remediated_20261012/test.parquet` | 8,350 | 2,180 |
| 合计 | 83,502 | 21,800 |

## 目录说明

- [三来源主实验数据](three_source_remediated_20261012/manifest.json)的清单、[划分规则](three_source_remediated_20261012/split_policy.json)和[核验报告](three_source_remediated_20261012/release_qa.json)随代码提供。三个 Parquet 文件随数据包发布。
- [类别描述](hanguard_two_source_remediated_20261012/descriptions.json)供论文材料整理与类别核对使用。五分类训练直接从主实验三份文件中选取样本，无需另行下载两来源子集。
- [中文安全字词扰动评测](safety_perturbation_test_20261104/README.md)仅公开实验设计、审核摘要和评测结果。主实验无需重建扰动样本。
- [中文语料参考资料](sources/reference/)包括早期类别定义和整理表格，供查阅来源时参考。

[数据说明](../docs/data.md)列出了字段含义、样本选择条件和评估范围。数据目录里的原始说明文件保留了构建时的文件清单，包括仅在原实验环境中保存的材料。实际下载内容以公开数据包为准。
