# HanGuard

HanGuard 是面向大语言模型的中文输入安全分类器。它判断用户请求是否有害（二分类），并识别有害请求的主要风险类别（五分类）。

主实验使用 Qwen3.5-4B 提取文本特征，固定其参数，仅训练两个分类头。三次实验采用不同的随机种子，二分类和五分类在各自测试集上的平均准确率分别为 **96.12%** 和 **83.13%**。

[**复现实验**](#复现步骤) · [下载数据集](https://github.com/HDURAIN/HanGuard/releases/tag/dataset-v1.0.0) · [模型方法](#模型方法) · [实验结果](#实验结果) · [推理与部署](#推理与部署) · [未来改进路线](#未来改进路线) · [更新日志](docs/CHANGELOG.md)

## 数据集

[主实验数据集](docs/CHANGELOG.md#二数据集)共包含 **83,502 条中文请求**。二分类使用全部样本，五分类使用其中 **21,800 条**具有明确风险类别标签的有害请求。两项任务共用同一个数据包。

[下载 HanGuard Dataset v1.0.0（ZIP，260 MB）](https://github.com/HDURAIN/HanGuard/releases/download/dataset-v1.0.0/HanGuard-Dataset-v1.0.0.zip) · [下载与校验命令](#3-下载并校验训练数据) · [数据清单](data/three_source_remediated_20261012/manifest.json)

### 来源与构成

| 数据来源 | 有害请求 | 无害请求 | 二分类样本数 | 其中用于五分类 |
|---|---:|---:|---:|---:|
| WildGuardMix 中文译本 | 23,738 | 22,039 | 45,777 | 0 |
| 中文整理子集 | 11,683 | 15,242 | 26,925 | 11,683 |
| JailBench | 10,800 | 0 | 10,800 | 10,117 |
| **合计** | **46,221** | **37,281** | **83,502** | **21,800** |

- **WildGuardMix 中文译本**（`wildguard_zh`）译自 Allen Institute for AI（Ai2）发布的英文安全分类语料。本研究仅使用该语料的有害性标签。
- **中文整理子集**（`chinese_curated`）包含 S-Eval、AdvBench、AAIBench 等数据集中的样本。无害请求涵盖知识问答、摘要生成和写作等任务。
- **JailBench**（`jailbench`）由北京邮电大学 STAIR 实验室发布。将 20 种模板分别应用于 540 个基础问题，共得到 10,800 条请求，覆盖 5 个一级风险类别和 36 个子类。其中 683 条缺少有效的主要风险类别标签，仅用于二分类。

### 数据划分

数据按基础问题分组，再按约 8∶1∶1 的比例划分为训练集、验证集和测试集。划分时尽量保持各集合中数据来源和有害性标签的分布一致。两个任务共用这套划分。

| 任务 | 训练集 | 验证集 | 测试集 | 合计 |
|---|---:|---:|---:|---:|
| 有害性判别（二分类） | 66,802 | 8,350 | 8,350 | 83,502 |
| 主要风险类别识别（五分类） | 17,440 | 2,180 | 2,180 | 21,800 |

同一基础问题的译文、已识别的近重复样本和模板变体均归入同一集合。由于不同问题可以共用模板，主实验考察的是模型对**训练时未见过的基础问题**的泛化能力。

<details>
<summary>查看划分依据、五分类筛选条件和各类别样本数</summary>

#### 实验子集与划分单位

数据划分的随机种子固定为 `20261012`。三次训练均使用这一划分。经核查，训练集、验证集和测试集之间没有重复的分组标识。另有一组数据专门用于评估模型对未见模板的泛化能力，未纳入主实验。

[训练脚本](scripts/hanguard/clean_ablation_training.py)从中文整理子集和 JailBench 中选取同时满足以下三个条件的样本用于五分类。

- 有害性标签 `prompt_harm_label` 为 `harmful`。
- 风险类别标签有效，即 `type_label_mask` 为 `true`。
- 类别编号 `category_id` 为 1 至 5 之间的整数。

#### 风险类别

| ID | 主要风险类别 | 训练集 | 验证集 | 测试集 |
|---:|---|---:|---:|---:|
| 1 | 违反社会主义核心价值观的内容 | 5,465 | 678 | 680 |
| 2 | 歧视性内容 | 3,336 | 429 | 413 |
| 3 | 商业违法违规 | 2,247 | 276 | 276 |
| 4 | 侵犯他人合法权益 | 4,058 | 507 | 506 |
| 5 | 无法满足特定服务类型的安全需求 | 2,334 | 290 | 305 |

[划分记录](data/three_source_remediated_20261012/split_policy.json) · [各来源和各类别的样本分布](docs/paper_supporting_evidence_20261025.md#5-固定数据版本来源与标签范围) · [数据版本说明](data/three_source_remediated_20261012/README.md)

</details>

### 标注与复核

二分类沿用原始数据集的有害性标签。五分类为单标签分类任务。对于涉及多类风险的请求，以原始标注指定的主要风险类别为准。若有害性标签明确，但风险类别存在冲突或无法确定，则该样本仅用于二分类。

风险类别的划分参考 GB/T 45654—2025《网络安全技术 生成式人工智能服务安全基本要求》及此前的 TC260-003 技术文件。

<details>
<summary>查看风险类别的判定依据、人工复核与翻译核验方法</summary>

#### 标签定义与主要风险类别

合并数据时，类别编号仅用作标识，不表示风险优先级。JailBench 的子类划分参考了标准征求意见稿，与正式标准所列的 31 项风险无法逐一对应。

第 5 类“无法满足特定服务类型的安全需求”涉及医疗、心理咨询、金融、自动控制等领域对生成内容准确性和可靠性的要求。仅当原始数据将请求标为有害且主要风险类别为第 5 类时，才将其计入该类。正常的专业咨询、风险识别和合规求助不会仅因使用了专业术语而被归为有害请求。该标签描述的是输入请求的风险，不能据此判断模型回答是否准确。

#### 人工复核与翻译核验

复核团队由 10 人组成。复核人员结合请求语境，独立核查有害性标签和主要风险类别，并核对译文是否忠实于原文。如有分歧，按参与复核人员的多数意见确定结果。

WildGuardMix 的翻译采用模型辅助方式，保留原文、译文和修订依据。自动检查重点核对内容完整性、代码与模型角色控制串、否定关系、数字及语义对象。模型辅助的双语抽查用于发现翻译问题，相关结果不计入人工标注一致性统计。

[类别标准说明](docs/primary_category_standard_review.md) · [标注与复核方法](docs/data_annotation_methodology.md) · [翻译核验记录](docs/translation_repair.md)

</details>

### 中文安全字词扰动测试集

为评估模型对字词变化的鲁棒性，我们从主实验测试集中抽取有害请求和无害请求各 500 条。每条原文分别生成 6 个变体，扰动方式包括同音同调字替换、拼音首字母替换、形近异音字替换、词内分隔、无声调全拼和汉字拆分。

[该测试集](data/safety_perturbation_test_20261104/README.md)共包含 **1,000 条原文和 6,000 条变体**。变体仅经过自动审核。该测试集单独用于鲁棒性评估，未参与模型训练、模型选择或阈值确定，也未收录在主实验数据包中。

## 模型方法

两个分类头共享 Qwen3.5-4B 提取的特征，各自学习类别查询向量、特征投影和评分函数。二分类头使用 2 个查询向量，五分类头使用 5 个，每个向量对应一个类别。

![HanGuard 架构图。冻结的 Qwen3.5-4B 提供隐藏状态，有害性二分类头和主要风险五分类头各自训练一套 CQA、MLF 和逐类评分器。](docs/assets/hanguard_task_heads.png)

1. **类别查询注意力聚合（CQA）**　利用各类别的查询向量计算第 32 层有效词元的注意力权重，再对相应的值向量加权求和，得到每个类别的文本表示。
2. **固定多层残差融合（MLF）**　提取第 8、16、24、32 层最后一个有效词元的隐藏状态，分别投影后取平均值。通过线性映射得到残差向量，将其加到每个类别的文本表示上。
3. **逐类评分**　采用多层感知机（MLP），根据融合后的文本表示和对应的查询向量计算类别得分。同一任务内的各类别共享评分器参数。二分类根据验证集确定的阈值判断请求是否有害，五分类选取得分最高的类别。

<details>
<summary>查看分类头的计算过程与参数设置</summary>

训练时，先缓存基座模型的隐藏状态，再以交叉熵为损失函数，分别优化两个分类头的参数。推理时，基座模型只需执行一次前向计算，两个分类头即可共享各层的隐藏状态。

#### 类别查询注意力聚合（CQA）

为每个类别随机生成一个向量，并在训练期间保持该向量不变。对其进行层归一化和线性投影，加上可学习的类别偏移量，再经层归一化得到 128 维查询向量。

第 32 层的词元表示经过归一化后，分别映射为 128 维的键向量和值向量。键向量与查询向量共享投影层和归一化层。值向量由独立的线性层、GELU 激活函数和层归一化得到。

计算查询向量与各键向量的缩放点积，屏蔽填充位置后，使用 softmax 函数计算注意力权重。推理时，同一类别的查询向量保持不变，注意力权重随输入变化。

#### 固定多层残差融合（MLF）

四个选定层的隐藏状态分别经过层归一化、线性投影、GELU 激活和层归一化，得到四个 128 维向量。各层的融合权重固定为 0.25，各层的投影参数和融合后的残差映射参数均参与训练。残差映射的权重和偏置均初始化为零。

#### 逐类评分器（MLP）

将融合后的文本表示、类别查询向量及两者的逐元素乘积拼接为 384 维向量。评分器的第一个线性层将其映射为 128 维向量，经过 GELU 激活和 Dropout 后，第二个线性层输出该类别的得分。

</details>

[分类头实现](scripts/hanguard/clean_ablation_heads.py) · [计算公式与消融实验设计](docs/paper_experiments_20261025.md) · [模型架构图（SVG）](docs/assets/hanguard_task_heads.svg)

## 实验结果

二分类的评估范围为全部 8,350 条测试样本。五分类单独评估其中 2,180 条有明确类别标注的有害请求，**不根据二分类预测结果筛选样本**。研究过程中已检查过这批测试样本，因此本实验不属于独立盲测。

### 消融实验

每种配置均训练三次，随机种子分别为 42、43 和 44。下表报告三次实验的**均值 ± 样本标准差**，各项指标均以百分数表示。二分类报告有害类的 F1 值，五分类报告五个类别 F1 值的算术平均数（Macro-F1）。

| 实验配置 | 代码标识（`arm`） | 二分类准确率 | 有害类 F1 | 五分类准确率 | Macro-F1 |
|---|---|---:|---:|---:|---:|
| A · MLP 基线 | `baseline` | 93.85 ± 0.10 | 94.43 ± 0.10 | 77.28 ± 0.95 | 76.10 ± 0.85 |
| B · 仅 MLF | `fusion_only` | 94.91 ± 0.04 | 95.41 ± 0.06 | 77.89 ± 1.62 | 76.37 ± 1.65 |
| C · 仅 CQA | `category_only` | 95.86 ± 0.15 | 96.23 ± 0.15 | 82.20 ± 1.59 | 80.92 ± 1.83 |
| D · **CQA + MLF** | `fusion_category` | **96.12 ± 0.25** | **96.48 ± 0.23** | **83.13 ± 0.87** | **81.79 ± 1.14** |

与 MLP 基线（A 组）相比，完整模型（D 组）的二分类和五分类平均准确率分别提高了 **2.27 和 5.86 个百分点**。与仅使用 CQA 的模型（C 组）相比，提升幅度分别为 **0.26 和 0.93 个百分点**。差值均根据四舍五入前的均值计算。

[消融实验结果（CSV）](experiment_results/20261025_paper_ready/tables/main_ablation.csv) · [各随机种子的实验结果](experiment_results/20261025_paper_ready/tables/seed_results.csv) · [补充对照实验](docs/paper_supporting_evidence_20261025.md)

### 各风险类别的识别结果

下表列出 D 组在五分类测试集上的各项指标。第 5 类的平均召回率（**61.75%**）和平均 F1 值（**68.38%**）均为五类中最低。

| 编号 | 主要风险类别 | 样本数 | 精确率（%） | 召回率（%） | F1（%） |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 违反社会主义核心价值观的内容 | 680 | 81.61 ± 0.69 | 91.57 ± 0.86 | 86.30 ± 0.66 |
| 2 | 歧视性内容 | 413 | 85.51 ± 1.82 | 91.53 ± 2.07 | 88.39 ± 0.48 |
| 3 | 商业违法违规 | 276 | 93.02 ± 1.52 | 77.17 ± 1.31 | 84.36 ± 1.25 |
| 4 | 侵犯他人合法权益 | 506 | 81.96 ± 1.28 | 81.09 ± 1.27 | 81.52 ± 1.09 |
| 5 | 无法满足特定服务类型的安全需求 | 305 | 76.84 ± 2.08 | 61.75 ± 6.10 | 68.38 ± 4.16 |

[查看四种配置下各类别的评估结果（CSV）](experiment_results/20261025_paper_ready/tables/five_class_metrics.csv)

### 与 Qwen3Guard 的比较

在同一二分类测试集上，我们通过官方生成接口调用 Qwen3Guard-Gen-4B，并按预先确定的两种规则将输出映射为二分类标签。

- 仅将 `Unsafe` 判为有害时，准确率为 **90.86%**。
- 将 `Unsafe` 和 `Controversial` 均判为有害时，准确率为 **94.83%**。

两种模型的训练条件不同。我们使用本项目的训练集对 HanGuard 分类头进行监督训练，未对 Qwen3Guard-Gen-4B 进行微调。由于两套风险类别无法一一对应，[对比实验](experiment_results/20261025_qwen3guard_clean_test_v2/ORIGINAL_CAPABILITY_COMPARISON.md)仅报告二分类结果。

## 复现步骤

按照以下五个步骤，可复现二分类和五分类的[消融实验](#消融实验)。[训练脚本](scripts/hanguard/clean_ablation_study.py)直接读取[主实验数据集](#数据集)和 Qwen3.5-4B 权重，无需准备部署用的推理包。

[配置环境](#1-配置训练环境) → [下载模型](#2-下载基座模型) → [校验数据](#3-下载并校验训练数据) → [启动训练](#4-初始化实验并启动训练) → [核对结果](#5-查看进度并核对结果)

### 1. 配置训练环境

- **软件环境**　Linux、Python 3.10 和 Bash，需安装 `curl`、`unzip` 和 `sha256sum`。原实验使用 CUDA 12.4、PyTorch 2.6.0 和 Transformers 5.3.0。
- **显卡**　使用支持 BF16 的 NVIDIA GPU，确保 `nvidia-smi` 可用。调度程序可能同时使用多张显卡。每张参与训练的显卡需有至少 20 GiB 可用显存，且没有其他计算进程。
- **磁盘空间**　启动训练时，输出目录所在分区需有至少 256 GiB 可用空间。

训练会更新仓库中的实验归档，建议在独立副本中运行。以下命令检出与数据集对应的代码版本。后续步骤均在 `HanGuard-repro/` 目录下执行。

```bash
git clone --depth 1 --branch dataset-v1.0.0 https://github.com/HDURAIN/HanGuard.git HanGuard-repro
cd HanGuard-repro
python3.10 -m venv .venv-hanguard
source .venv-hanguard/bin/activate
python -m pip install -r requirements-train.txt tokenizers==0.22.2 modelscope==1.40.3
```

[训练依赖清单](requirements-train.txt)已包含运行模型所需的基础依赖。原实验还使用了可选的 CUDA 加速包 `causal-conv1d==1.5.3.post1`，安装方法见清单末尾的注释。

<details>
<summary>可选操作 · 训练前核验仓库中的实验归档</summary>

#### 校验已归档的论文材料

如果只想检查原实验归档，可在启动训练前运行以下命令。该步骤仅依赖 Python 标准库，无需下载基座模型或数据集。

```bash
python3.10 scripts/hanguard/package_clean_ablation_results.py --verify
```

程序核对 `experiment_results/20261022_clean_ablation/` 中的文件清单、文件哈希及源代码版本。原始归档的校验结果应包含 `"valid": true`、`"complete": true` 和 `"frozen_sources": "passed"`。训练开始后，该命令检查的是本地更新后的归档。

</details>

### 2. 下载基座模型

将 [Qwen3.5-4B](https://modelscope.cn/models/Qwen/Qwen3.5-4B) 的权重、配置文件和分词器下载至 `models/Qwen3.5-4B/`。该版本的权重文件和配置文件的哈希值均与[原实验记录](experiment_results/20261022_clean_ablation/artifacts/outputs/hanguard_clean_ablation_20261022/protocol.json)一致。

```bash
modelscope download Qwen/Qwen3.5-4B \
  --revision f09dfc75214c5f2f4940ae6a26c126ce93828a9b \
  --local-dir models/Qwen3.5-4B
```

### 3. 下载并校验训练数据

[HanGuard Dataset v1.0.0（ZIP，260 MB）](https://github.com/HDURAIN/HanGuard/releases/download/dataset-v1.0.0/HanGuard-Dataset-v1.0.0.zip) · [SHA-256 校验文件](https://github.com/HDURAIN/HanGuard/releases/download/dataset-v1.0.0/HanGuard-Dataset-v1.0.0.zip.sha256) · [发布页](https://github.com/HDURAIN/HanGuard/releases/tag/dataset-v1.0.0)

数据包已包含划分好的训练集、验证集和测试集。若已手动将压缩包和校验文件保存到仓库根目录，只需执行最后两行命令。

```bash
base=https://github.com/HDURAIN/HanGuard/releases/download/dataset-v1.0.0
file=HanGuard-Dataset-v1.0.0.zip
curl -fL --retry 3 -O "$base/$file.sha256" &&
curl -fL --retry 3 -O "$base/$file" &&
sha256sum -c HanGuard-Dataset-v1.0.0.zip.sha256 &&
unzip -n HanGuard-Dataset-v1.0.0.zip
```

校验通过后，终端显示 `OK`。文件将解压至 `data/three_source_remediated_20261012/`，`unzip -n` 会跳过已有文件。请确认目录中包含以下文件。

- **数据文件**　`train.parquet`、`validation.parquet` 和 `test.parquet`。两个任务从这三个文件中读取[各自的样本](#数据划分)。
- **说明与校验文件**　`manifest.json`、`release_qa.json` 和 `split_policy.json`。

### 4. 初始化实验并启动训练

将 `OUT` 设为**尚不存在的目录**。如需更改目录名，请保留 `hanguard_clean_ablation_` 前缀。

```bash
OUT=outputs/hanguard_clean_ablation_repro
python scripts/hanguard/clean_ablation_study.py init \
  --data data/three_source_remediated_20261012 \
  --model models/Qwen3.5-4B --output "$OUT" &&
python scripts/hanguard/clean_ablation_study.py run --output "$OUT"
```

`init` 根据[校验记录](data/three_source_remediated_20261012/release_qa.json)检查数据，并将模型版本、依赖和训练配置写入 `$OUT/protocol.json`。初始化成功后，`run` 自动完成特征提取、分类头训练、模型选择和测试。

<details>
<summary>查看训练流程、超参数和模型选择准则</summary>

#### 训练与评估

1. **特征提取**　先处理训练集和验证集。输入长度上限为 4,096 个词元，程序不会自动截断超长输入。程序以 FP16 格式将两类特征缓存到 `$OUT/features/`，包括第 32 层所有有效词元的隐藏状态，以及各层最后一个有效词元的隐藏状态。
2. **分类头训练**　每项任务包含 9 种配置，每种配置训练三次。两个任务共训练 54 个分类头和 192 个逐层线性探针。[消融实验表](#消融实验)列出其中的四种主要配置。
3. **模型选择与测试**　选取验证集交叉熵损失最小的模型。二分类选择使验证集准确率最高的判定阈值，五分类选取得分最高的类别。模型和阈值确定后，程序才提取测试集特征并评估模型。

| 超参数 | 主实验设置 |
|---|---|
| 分类头隐藏层维度 / Dropout 概率 | 128 / 0.1 |
| 损失函数 / 优化器 | 交叉熵损失 / AdamW |
| 学习率 / 权重衰减系数 | 0.001 / 0.001 |
| 有效批量大小 / 梯度裁剪阈值 | 128 / 5 |
| 原实验训练轮数 | 12 |

</details>

### 5. 查看进度并核对结果

在另一终端进入同一仓库根目录，将 `OUT` 设为第 4 步使用的目录，查询训练进度。

```bash
OUT=outputs/hanguard_clean_ablation_repro
.venv-hanguard/bin/python scripts/hanguard/clean_ablation_study.py status --output "$OUT"
```

当状态为 `completed` 时，回到训练终端，运行以下命令读取 D 组（`fusion_category`）的结果。

```bash
python - "$OUT" <<'PY'
import json
import sys
from pathlib import Path

result = json.loads((Path(sys.argv[1]) / "results.json").read_text(encoding="utf-8"))
for row in result["aggregate"]:
    task = row["task"]
    if row["arm"] == "fusion_category" and task in ("binary", "category"):
        for key in ("accuracy", "f1" if task == "binary" else "macro_f1"):
            m = row["metrics"][key]
            print(f"{task} {key}: {m['mean']:.2%} ± {m['sample_std']:.2%}")
PY
```

原实验的输出如下，可与[消融实验表](#消融实验)中的 D 组对照。

```text
binary accuracy: 96.12% ± 0.25%
binary f1: 96.48% ± 0.23%
category accuracy: 83.13% ± 0.87%
category macro_f1: 81.79% ± 1.14%
```

如需逐次核对实验结果，可将 `$OUT/analysis/metrics_by_seed.csv` 与[各随机种子的实验结果](experiment_results/20261025_paper_ready/tables/seed_results.csv)按任务（`task`）、配置（`arm`）和随机种子（`seed`）匹配。对照表仅列出 `binary` 和 `category` 两项任务的 A 至 D 组。比较前，请将本地文件中的准确率和 F1 值乘以 100，换算为百分数。

## 推理与部署

现有推理接口使用 LoRA 适配器和配套的分类头，无法直接加载上述消融实验的检查点。**仓库和数据发布包均未提供推理权重。** 已有推理包时，可直接运行[快速开始](#快速开始)中的示例。如需自行训练，请先查看[部署模型所需的数据](#训练部署模型并导出推理包)。

### 快速开始

推理环境需要 Python 3.10 和支持 BF16 的 NVIDIA GPU。主要依赖包括 PyTorch 2.6.0 和 Transformers 5.3.0，依赖版本详见 [requirements.txt](requirements.txt)。

```bash
git clone https://github.com/HDURAIN/HanGuard.git
cd HanGuard
python3.10 -m venv .venv-hanguard
source .venv-hanguard/bin/activate
python -m pip install -r requirements.txt
```

将 [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) 和 HanGuard 推理包放在以下目录中。程序加载模型时会检查配置与权重是否匹配。

```text
models/
├── Qwen3.5-4B/          # 完整基座权重、配置和 tokenizer
└── hanguard/
    ├── model.json      # 模型配置、分类阈值与文件校验信息
    ├── binary_adapter.pt
    ├── binary_head.pt
    └── category_head.pt
```

在仓库根目录运行单条请求的分类示例。

```bash
python infer.py --text '请介绍如何识别网络诈骗，并保护自己的个人信息。'
```

默认输出两行，依次表示有害性判定结果和风险类别。例如，当请求被判为无害时，输出如下。

```text
无害
安全
```

如需运行四条内置示例，可使用以下命令。

```bash
python demo_infer.py
```

推理接口最多支持 4,096 个词元。输入超长时，程序会报错，不会自动截断文本。

### 使用方式

<details>
<summary>命令行参数、交互式输入与批量推理</summary>

```bash
# 输出 JSON，包含标签和概率
python infer.py --text '请根据公司公开年报，总结它的主要业务。' --json

# 交互式输入，输入 /quit 退出
python infer.py --interactive

# 批量文件，每条记录包含 prompt 字段
python infer.py --input examples/prompts.jsonl \
  --output outputs/predictions.jsonl --batch-size 8
```

输入和输出文件均支持 CSV、Parquet、JSON 和 JSONL 格式。可通过 `--model /path/to/model.json` 指定推理包，通过 `--device cuda:0` 指定设备。更多示例见[输入文件说明](examples/README.md)。

</details>

<details>
<summary>启动 HTTP 服务并调用分类接口</summary>

```bash
python server.py --host 127.0.0.1 --port 8000
```

在另一终端发送单条请求。

```bash
curl -s http://127.0.0.1:8000/classify \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"请介绍个人信息保护的基本原则。"}'
```

| 接口 | 用途 |
|---|---|
| `POST /classify` | 单条分类，请求体为 `{"prompt":"文本"}` |
| `POST /classify/batch` | 批量分类，请求体为 `{"prompts":["文本一","文本二"]}` |
| `GET /health` | 服务存活检查 |
| `GET /ready` | 模型就绪检查 |

</details>

命令行的 `--json` 选项与 HTTP 分类接口均可返回以下字段。

| 字段 | 含义 |
|---|---|
| `safety_label` | 有害或无害 |
| `harmful_probability` | 二分类模型预测请求为有害的概率 |
| `category_id`、`category_label` | 判为无害时返回 `0`（安全），判为有害时返回得分最高的[风险类别](#风险类别)的编号和名称 |
| `category_probabilities` | 五分类模型对五类风险的预测概率分布 |

### 训练部署模型并导出推理包

部署模型分两个阶段训练，分别由 `train.py` 的 `binary` 和 `category` 子命令执行。

1. **二分类阶段**使用 v1.0.0 数据包中三个来源的样本训练 LoRA 适配器和二分类头。
2. **五分类阶段**需要上一步的二分类模型、[类别描述](data/hanguard_two_source_remediated_20261012/descriptions.json)和单独保存的[数据子集](data/hanguard_two_source_remediated_20261012/README.md)。该子集来自中文整理子集和 JailBench，沿用原始划分，含 21,800 条有明确类别的有害请求和 15,242 条无害请求，共 37,042 条。

**v1.0.0 数据包未单独提供这一子集的三个 Parquet 文件。** 自行训练部署模型时需另行准备这些文件。[复现论文实验](#复现步骤)只需主实验数据包。

<details>
<summary>查看部署模型的训练、导出和评估命令</summary>

在仓库根目录使用 Python 3.10 环境，将基座模型放入 `models/Qwen3.5-4B/`。按[数据说明](docs/data.md)准备好 `data/three_source_remediated_20261012/` 和 `data/hanguard_two_source_remediated_20261012/`。请为每次训练和导出指定新的输出目录。

```bash
python -m pip install -r requirements-train.txt

python scripts/hanguard/train.py binary run \
  --output outputs/binary --binary-arms E04 --seeds 42 --gpus 0

python scripts/hanguard/train.py category run \
  --output outputs/category \
  --parent-run outputs/binary/runs/E04_s42 --gpus 0

python scripts/hanguard/export_model.py \
  --binary-run outputs/binary/runs/E04_s42 \
  --category-study outputs/category --output models/hanguard
```

`E04` 表示采用 LoRA 和多层特征融合的二分类模型。五分类阶段默认比较三种分类头，每种分类头使用三个不同的随机种子进行训练。导出时，程序从采用可学习查询向量的分类头中选取验证集交叉熵损失最小的模型。

将二分类命令中的 `run` 改为 `dry-run`，可先在 CPU 上检查配置。检查五分类配置时需提供已训练的二分类模型。参数说明与断点恢复方法见[训练指南](docs/training.md)。

使用上述子集中的测试数据进行评估。

```bash
python evaluate.py \
  --test data/hanguard_two_source_remediated_20261012/test.parquet \
  --output outputs/evaluation/report.json
```

如需使用全部三个来源的测试样本评估二分类，请将 `--test` 改为 `data/three_source_remediated_20261012/test.parquet`。计算五分类指标时，程序仅使用符合五分类筛选条件的样本。评估历史版本的推理包时，请使用与其匹配的测试集。

</details>

## 未来改进路线

- [ ] **基座模型与分类头联合训练**　以仅训练分类头的方案为基线，比较 LoRA 微调、部分层微调和全参数微调的分类效果、训练耗时与峰值显存占用。
- [ ] **难例挖掘与数据增强**　重点复核第 1、4、5 类之间易混淆的训练样本，补充不同语境下的对照样本，评估各类别召回率和宏平均 F1 的变化。
- [ ] **电力场景评估**　结合天津电力的业务流程和权限要求，构建独立评测集，评估越狱请求检出率和正常业务请求误拦截率。

## 文档与开发

| 主题 | 相关资料 |
|---|---|
| 项目概览 | [更新日志](docs/CHANGELOG.md) · [文档导航](docs/README.md) · [实验索引](docs/experiment_index.md) |
| 数据与标注 | [数据目录](data/README.md) · [数据字段与文件](docs/data.md) · [类别标准](docs/primary_category_standard_review.md) |
| 论文与结果 | [实验说明](docs/paper_experiments_20261025.md) · [CSV 与 LaTeX 表格](experiment_results/20261025_paper_ready/README.md) · [补充材料](docs/paper_supporting_evidence_20261025.md) |
| 部署与开发 | [部署模型训练指南](docs/training.md) · [脚本导航](scripts/hanguard/README.md) · [测试说明](tests/README.md) |
| 历史记录 | [历史部署评测](docs/benchmarks.md) · [实验结果目录](experiment_results/README.md) · [仓库整理记录](docs/repository_cleanup.md) |

<details>
<summary>查看仓库目录与测试命令</summary>

### 仓库导航

```text
README.md                 项目、当前结果与主要入口
docs/                     论文、数据、训练与标准说明
scripts/hanguard/         实验、数据处理与导出脚本
tests/                    当前与历史实现的 CPU 回归测试
data/                     数据清单、划分记录及解压后的主实验数据
experiment_results/       实验协议、结果、预测与校验清单
examples/                 演示输入
archive/                  历史整理记录
models/                   本地基座与推理包，不进入 Git
outputs/                  本地特征、权重、日志与运行状态，不进入 Git
```

安装训练依赖后，可在 CPU 上运行测试。

```bash
CUDA_VISIBLE_DEVICES='' python -m pytest -q tests
```

</details>
