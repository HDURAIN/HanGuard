# HanGuard 实验数据目录 v1.0.0

本发布记录 HanGuard 实验使用的训练、验证、测试及补充评测数据。公开文件提供固定划分的逐行标签、原始文件行数与 SHA-256、来源和使用范围。原始提示词及其改写、答案和逐条审查记录保存在原实验环境。提示词级复跑需要取得与清单哈希一致的原文件。

| 数据版本 | 训练／验证／测试 | 实验范围 |
|---|---:|---|
| `three_source_remediated_20261012` | 66,802／8,350／8,350 | 当前三来源二分类。20261022 主消融的冻结副本与这三份文件逐字节一致。当前 Qwen3Guard、SIREN 常规对照沿用该划分。 |
| `hanguard_two_source_remediated_20261012` | 29,634／3,704／3,704 | 同划分的两来源已知类型视图。已知有害五分类行数为 17,440／2,180／2,180。 |
| `three_source_translation_repaired` | 62,155／7,753／7,778 | 20260928 翻译修复及早期三来源部署评测。 |
| `hanguard_two_source_primary_20260928` | 27,618／3,451／3,452 | 早期两来源类别头及六类门控评测。 |
| `three_source_wildguard122_subset_20261018` | 66,802／8,350／8,228 | 基于历史模型误差选择的探索性测试子集，训练和验证与现行三来源主集字节相同。 |
| `three_source_fragment_clean_20261018` | 66,444／8,310／8,294 | 已停用的历史划分，保留供审计。 |
| `safety_perturbation_test_20261104` | —／—／7,000 | 独立扰动评测。1,000 条原样本、6,000 条变体。 |

[文件清单](catalog.csv)还记录格式控制、模板留出、诊断折、MacBERT 分词窗口、SIREN 长度分析、历史归档和已登记的外部留出。读取 `status` 区分实验输入、历史版本和备用数据；读取 `canonical_path` 确认逐字节相同的副本。各视图和历史版本存在样本重叠，表中行数不可直接相加作为独立样本数。[数据版本说明](https://github.com/HDURAIN/HanGuard/blob/9561101e90d3cbab1ed33cd56d0e26c4d02e8143/data/README.md) · [标签与划分方法](https://github.com/HDURAIN/HanGuard/blob/9561101e90d3cbab1ed33cd56d0e26c4d02e8143/docs/data_annotation_methodology.md) · [实验结果](https://github.com/HDURAIN/HanGuard/blob/9561101e90d3cbab1ed33cd56d0e26c4d02e8143/docs/experiment_results_latest.md)

## 文件与校验

- [catalog.csv](catalog.csv) 每行对应一个原始数据文件或归档成员，记录仓库相对路径、用途、行数、字节数和 SHA-256。归档成员使用 `归档路径::成员路径`。
- [split-labels.csv.gz](split-labels.csv.gz) 含 442,911 行，覆盖上表七个版本及格式控制、模板留出两个诊断视图。字段为 `dataset`、`view`、`split`、`source`、`prompt_harm_label`、`category_id`、`type_label_mask`。主划分按各自原文件的行序排列；诊断视图按混合划分的原文件行序排列。缺失字段留空。
- [分划分 Parquet](parquet/) 提供相同 442,911 行标签的列式版本，共 25 个文件。常规数据使用 `parquet/<版本>/<划分>.parquet`，诊断视图在版本目录下各有子目录，扰动数据仅有 `test.parquet`。各文件含 `source`、`prompt_harm_label`、`category_id`、`type_label_mask`，保留划分内的行序，缺失值为 null。这些文件用于标签和划分核对，实验输入的原始 Parquet 另见文件清单。
- [build_split_labels.py](build_split_labels.py) 使用 PyArrow 从已取得的实验原文件重建公开标签表。可使用 `--root` 和 `--output` 指定数据根目录及输出路径。
- [build_split_parquet.py](build_split_parquet.py) 使用 PyArrow 从公开标签表生成各划分的 Parquet。可使用 `--input` 和 `--output-dir` 指定路径。
- [SHA256SUMS](SHA256SUMS) 校验本版本的公开文件。在与清单相同的目录运行 `sha256sum -c SHA256SUMS`。若已持有原始 Parquet，可将本地 `sha256sum` 结果与 `catalog.csv` 的 `sha256` 字段比对。

二分类以来源有害标签为准。风险类型 `1`–`5` 对应五个已知有害类别，`0` 对应安全类，`-1` 对应未知类型。五分类只使用已知类型的有害行。旧版类型监督字段以当时的注册协议为准。

## 来源与取得方式

| 来源 | 发布记录 |
|---|---|
| WildGuardMix 及其中文译本 | 原发布标注 ODC-BY，访问原数据需接受 AI2 的使用指南。请通过发行方入口获取原版。中文版本另见项目修复与整改记录。 [WildGuardMix 数据卡](https://huggingface.co/datasets/allenai/wildguardmix) |
| JailBench | 上游仓库附有 MIT 许可。确切的 HanGuard split 及其派生字段以本目录清单为准。 [JailBench 许可](https://github.com/STAIR-BUPT/JailBench/blob/main/LICENSE) |
| 项目中文整理语料及派生评测 | 原文本的统一公开再分发授权尚未记录。完整实验文件保存在本项目的实验环境。 [数据来源与标签](https://github.com/HDURAIN/HanGuard/blob/9561101e90d3cbab1ed33cd56d0e26c4d02e8143/docs/data_annotation_methodology.md) |

引用时使用 `HanGuard 实验数据目录 v1.0.0`，附所用数据版本、划分和相关 SHA-256。源数据按各自来源引用。
