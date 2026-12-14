# 主实验数据

从 [HanGuard Dataset v1.0.0](https://github.com/HDURAIN/HanGuard/releases/tag/dataset-v1.0.0) 下载压缩包后，在仓库根目录完成[校验与解压](https://github.com/HDURAIN/HanGuard/blob/paper-v1.0.1/README.md#复现步骤)。`data/three_source_remediated_20261012/` 应包含 `train.parquet`、`validation.parquet`、`test.parquet` 以及对应的 [manifest.json](../data/three_source_remediated_20261012/manifest.json)、[release_qa.json](../data/three_source_remediated_20261012/release_qa.json) 和 [split_policy.json](../data/three_source_remediated_20261012/split_policy.json)。只克隆代码仓库无法获得三个 Parquet 文件。

## 来源与任务

| 数据来源 | 来源字段 | 二分类 | 五分类 |
|---|---|---:|---:|
| WildGuardMix 中文译本 | `wildguard_zh` | 45,777 | 0 |
| 中文整理子集 | `chinese_curated` | 26,925 | 11,683 |
| JailBench | `jailbench` | 10,800 | 10,117 |
| 合计 | | 83,502 | 21,800 |

二分类使用全部请求，其中有害 46,221 条，无害 37,281 条。五分类使用中文整理子集和 JailBench 中具有明确主要风险类别的有害请求。JailBench 中有 683 条请求缺少有效的主要风险类别标签，仍用于二分类。

## 关键字段

| 字段 | 含义 |
|---|---|
| `base_id` | 样本标识 |
| `group_id` | 划分用的分组标识，同一组只出现在一个集合 |
| `source` | 样本来源，取值见上表 |
| `prompt` | 待分类的中文请求 |
| `prompt_harm_label` | 有害性标签，`harmful` 为有害，`unharmful` 为无害 |
| `type_label_mask` | 标明主要风险类别标签是否可用于类别监督 |
| `category_id` | 主要风险类别编号，五分类使用 1 至 5 |

[训练代码](../scripts/hanguard/clean_ablation_training.py)在每个集合中筛选同时符合以下条件的五分类样本。

1. `source` 为 `chinese_curated` 或 `jailbench`。
2. `prompt_harm_label` 为 `harmful`。
3. `type_label_mask` 为 `true` 且 `category_id` 为 1 至 5 之间的整数。

## 划分与评估

划分随机种子固定为 `20261012`。同一基础问题的模板变体及已识别的近重复样本按组分配。训练时使用的三个随机种子 42、43、44 均沿用这一划分。五分类沿用二分类中每条样本所属的集合。

| 评估范围 | 训练集 | 验证集 | 测试集 |
|---|---:|---:|---:|
| 有害性二分类 | 66,802 | 8,350 | 8,350 |
| 主要风险五分类 | 17,440 | 2,180 | 2,180 |

独立五分类评估使用全部 2,180 条符合条件的测试样本，不按二分类预测结果筛选。双阶段系统的补充评估另包含两个来源中的 1,524 条无害请求，共 3,704 条。两项评估的样本范围不同。

## 公开范围

主实验的三个集合可从同一数据包获得。原始数据说明还记录了格式对照、模板留出和部分逐条审核材料，这些文件未收入该数据包。[中文安全字词扰动测试集](../data/safety_perturbation_test_20261104/README.md)单独用于鲁棒性评估。原始清单和说明按[实验协议](../experiment_results/20261022_clean_ablation/artifacts/outputs/hanguard_clean_ablation_20261022/protocol.json)保留，便于核对数据版本。

[数据目录](../data/README.md) · [标注与复核](data_annotation_methodology.md) · [类别定义](primary_category_standard_review.md) · [翻译质量控制](translation_repair.md)
