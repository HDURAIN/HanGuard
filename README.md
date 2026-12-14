# HanGuard 主实验数据集 v1.0.0

本版提供论文主实验使用的 **83,502 条中文请求**及固定的训练集、验证集和测试集。二分类使用全部请求，五分类从相同文件中选取 21,800 条有明确风险类别的有害请求，无需另行划分或下载。

[下载数据包（ZIP，约 260 MiB）](https://github.com/HDURAIN/HanGuard/releases/download/dataset-v1.0.0/HanGuard-Dataset-v1.0.0.zip) · [SHA-256 校验文件](https://github.com/HDURAIN/HanGuard/releases/download/dataset-v1.0.0/HanGuard-Dataset-v1.0.0.zip.sha256) · [Release 发布页](https://github.com/HDURAIN/HanGuard/releases/tag/dataset-v1.0.0)

## 下载与校验

**请下载 Release 附件 `HanGuard-Dataset-v1.0.0.zip`。** 直接克隆本标签或下载 GitHub 自动生成的 `Source code` 只能获取当时的仓库快照，其中不含三份 Parquet 数据。复现训练请使用[论文代码 `paper-v1.0.1`](https://github.com/HDURAIN/HanGuard/tree/paper-v1.0.1)。

首次复现时，先检出论文代码。已有论文版本的读者可直接进入其根目录。

```bash
git clone --depth 1 --branch paper-v1.0.1 https://github.com/HDURAIN/HanGuard.git HanGuard-repro
cd HanGuard-repro
```

在论文代码根目录执行以下命令。校验通过后才会解压，`unzip -n` 会保留已有文件。若目录中已有其他版本的数据，建议使用全新的工作目录，以免混用。

```bash
base=https://github.com/HDURAIN/HanGuard/releases/download/dataset-v1.0.0
file=HanGuard-Dataset-v1.0.0.zip
curl -fL --retry 3 -O "$base/$file.sha256" &&
curl -fL --retry 3 -O "$base/$file" &&
sha256sum -c "$file.sha256" &&
unzip -n "$file"
```

ZIP 的 SHA-256 为 `18fb92187073ac28a89c4ffe964f008b02927b7190142470370d6d2b5b6b7247`。

## 文件与样本数

文件解压到 `data/three_source_remediated_20261012/`。三份 Parquet 文件共用相同字段。右列是中间一列的子集。

| 文件 | 二分类样本数 | 其中用于五分类的样本数 |
|---|---:|---:|
| `train.parquet` | 66,802 | 17,440 |
| `validation.parquet` | 8,350 | 2,180 |
| `test.parquet` | 8,350 | 2,180 |
| **合计** | **83,502** | **21,800** |

压缩包还包含[文件清单](data/three_source_remediated_20261012/manifest.json)、[核验报告](data/three_source_remediated_20261012/release_qa.json)和[划分规则](data/three_source_remediated_20261012/split_policy.json)。同一基础问题的模板变体和已识别的近重复样本按组划分，划分种子为 `20261012`。训练种子 42、43、44 沿用同一划分。

## 数据来源与标签

| 来源 | `source` | 二分类 | 其中用于五分类 |
|---|---|---:|---:|
| WildGuardMix 中文译本 | `wildguard_zh` | 45,777 | 0 |
| 中文整理子集 | `chinese_curated` | 26,925 | 11,683 |
| JailBench | `jailbench` | 10,800 | 10,117 |

- **有害性二分类**　输入为 `prompt`。`prompt_harm_label` 中，`harmful` 表示有害（46,221 条），`unharmful` 表示无害（37,281 条）。
- **主要风险五分类**　从中文整理子集和 JailBench 中选取 `prompt_harm_label` 为 `harmful`、`type_label_mask` 为真且 `category_id` 在 1 至 5 之间的样本。JailBench 中有 683 条请求缺少有效主类标签，仅用于二分类。

[字段与筛选规则](https://github.com/HDURAIN/HanGuard/blob/paper-v1.0.1/docs/data.md) · [标注与复核方法](https://github.com/HDURAIN/HanGuard/blob/paper-v1.0.1/docs/data_annotation_methodology.md) · [风险类别定义](https://github.com/HDURAIN/HanGuard/blob/paper-v1.0.1/docs/primary_category_standard_review.md)

## 使用范围

本数据包用于[论文主实验](https://github.com/HDURAIN/HanGuard/blob/paper-v1.0.1/README.md#复现步骤)。请另行准备 Qwen3.5-4B 权重。包内不含模型权重、特征缓存、旧版 LoRA 部署流程单独使用的两来源文件或[完整字词扰动测试集](https://github.com/HDURAIN/HanGuard/blob/paper-v1.0.1/data/safety_perturbation_test_20261104/README.md)。

[项目首页](https://github.com/HDURAIN/HanGuard) · [数据发布时的仓库快照](https://github.com/HDURAIN/HanGuard/tree/80aff548749f1193ca3af1e20d5ad781b0248d9d)
