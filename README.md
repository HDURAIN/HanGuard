# HanGuard

HanGuard 是面向大语言模型应用的中文输入安全分类器。它在请求进入业务模型前判断输入是否有害，并为有害请求给出一个主要风险类别。

[数据集](#数据集) · [模型方法](#模型方法) · [实验结果](#实验结果) · [复现步骤](#复现步骤) · [快速开始](#快速开始) · [使用方式](#使用方式) · [仓库导航](#仓库导航) · [更新日志](docs/CHANGELOG.md)

## 功能

- **论文实验**　在冻结的 Qwen3.5-4B 上结合[类别查询注意力聚合（CQA）与固定多层残差融合（MLF）](#模型方法)。三个训练种子的测试集平均准确率为有害性二分类 **96.12%**、主要风险五分类 **83.13%**。按[复现步骤](#复现步骤)可重跑两项实验。
- **应用接入**　准备好[兼容推理包](#快速开始)后，可通过[命令行、批量文件或 HTTP 服务](#使用方式)获取判断结果和概率。两个分类头共用一次基座前向计算，输入超过 4,096 个词元时会报错，不自动截断。

## 数据集

[HanGuard Dataset v1.0.0](https://github.com/HDURAIN/HanGuard/releases/tag/dataset-v1.0.0) 包含主实验的 **83,502 条中文请求**，其中有害 **46,221 条**，无害 **37,281 条**。下载并解压后即可按原划分训练两个任务。五分类使用其中 **21,800 条**有明确主类的有害请求，无需另行下载。

[下载训练数据（ZIP，260 MB）](https://github.com/HDURAIN/HanGuard/releases/download/dataset-v1.0.0/HanGuard-Dataset-v1.0.0.zip) · [下载与校验命令](#3-下载并校验训练数据) · [数据清单](data/three_source_remediated_20261012/manifest.json) · [更新日志](docs/CHANGELOG.md#二数据集)

### 来源与构成

| 数据来源 | 有害请求 | 无害请求 | 二分类合计 | 其中用于五分类 |
|---|---:|---:|---:|---:|
| WildGuardMix 中文译本 | 23,738 | 22,039 | 45,777 | 0 |
| 中文整理子集 | 11,683 | 15,242 | 26,925 | 11,683 |
| JailBench | 10,800 | 0 | 10,800 | 10,117 |
| **合计** | **46,221** | **37,281** | **83,502** | **21,800** |

- **WildGuardMix 中文译本**（`wildguard_zh`）的英文原版由 Allen Institute for AI（Ai2）发布，用于训练安全分类器。主实验只使用该来源的有害性标签。
- **中文整理子集**（`chinese_curated`）包含 S-Eval、AdvBench、AAIBench 等来源的样本。无害指令涵盖知识问答、摘要、写作等常见任务。
- **JailBench**（`jailbench`）来自北京邮电大学 STAIR 实验室的中文越狱评测数据。540 个基础问题各有 20 种模板，实际覆盖 5 个一级风险领域、36 个细类。其中 683 条缺少可用的主类标签，仅参加二分类。

### 数据标注、复核与划分

二分类保留来源的有害／无害标签。五分类沿用来源给出的单一主要风险类别，类别框架参考 **GB/T 45654—2025《网络安全技术 生成式人工智能服务安全基本要求》**及此前的 TC260 文件。来源标签冲突或类型未知时，仅保留二分类监督。

#### 实验子集与划分单位

| 任务 | 训练集 | 验证集 | 测试集 | 合计 |
|---|---:|---:|---:|---:|
| 有害性二分类 | 66,802 | 8,350 | 8,350 | 83,502 |
| 主要风险五分类 | 17,440 | 2,180 | 2,180 | 21,800 |

**五分类筛选规则**　[训练脚本](scripts/hanguard/clean_ablation_training.py)只从中文整理子集和 JailBench 中选取 `prompt_harm_label=harmful`、`type_label_mask=true` 且 `category_id` 为 1–5 的请求。五分类沿用原划分，独立评测全部 2,180 条测试样本，不依赖二分类预测。

**分组划分规则**　按约 80% / 10% / 10% 分配训练、验证和测试样本，同时平衡来源与有害性。数据划分使用固定种子 `20261012`，三个训练种子共用这一划分。同一基础问题的译文、已知近重复和模板变体整组划分，已登记分组的跨集重叠为 0。不同问题可以共享模板，因此主实验检验对**未见基础问题**的泛化能力。模板留出数据单独保存，不计入主实验结果。

[划分记录](data/three_source_remediated_20261012/split_policy.json) · [各来源和各类别的样本分布](docs/paper_supporting_evidence_20261025.md#5-固定数据版本来源与标签范围) · [数据版本说明](data/three_source_remediated_20261012/README.md)

<details>
<summary>查看五类样本分布、标注边界与人工复核方法</summary>

#### 风险类别

| ID | 主要风险类别 | 训练集 | 验证集 | 测试集 |
|---:|---|---:|---:|---:|
| 1 | 违反社会主义核心价值观的内容 | 5,465 | 678 | 680 |
| 2 | 歧视性内容 | 3,336 | 429 | 413 |
| 3 | 商业违法违规 | 2,247 | 276 | 276 |
| 4 | 侵犯他人合法权益 | 4,058 | 507 | 506 |
| 5 | 无法满足特定服务类型的安全需求 | 2,334 | 290 | 305 |

#### 标签定义与主要风险类别

- **多类风险并存时**，沿用来源指定的主类。合并数据时不按类别编号设置优先级。JailBench 的细类参考较早的标准征求意见稿，与正式国标的 31 项风险没有逐项对应关系。
- **第 5 类**关注医疗、心理咨询、金融、自动控制等高安全要求场景中的准确性与可靠性。只有来源标为有害且主类为 5 的请求才计入。正常专业咨询、风险识别和合规求助不会因出现领域词汇而自动归入这一类。标签描述请求风险，不能据此判断模型回答是否准确。

#### 人工复核与翻译核验

10 人团队独立复核请求语境、有害性、主类和译文原意，有分歧时按参与复核者的多数意见确定结论。WildGuardMix 采用模型辅助翻译，保留原文、译文和修订依据，并检查完整性、代码与控制串、否定、数字及语义对象。自动检查和模型辅助的双语抽查用于定位问题，不计入人工一致性统计。

[类别标准说明](docs/primary_category_standard_review.md) · [标注与复核方法](docs/data_annotation_methodology.md) · [翻译核验记录](docs/translation_repair.md)

</details>

### 中文安全字词扰动测试集

[专项鲁棒性评测](data/safety_perturbation_test_20261104/README.md)从固定测试集中抽取 **1,000 条原文**（有害、无害各 500 条），针对每条原文分别生成 6 种变体，包括同音同调、拼音首字母、形近异音、词内分隔、无调全拼和汉字拆分。原文和 **6,000 条变体**共 7,000 行，对应 1,000 个独立分组。

变体经过机器审查，未做人工复核。专项数据不参与训练、选模或阈值选择，未包含在 v1.0.0 主实验压缩包中。

## 模型方法

![HanGuard 架构图。冻结的 Qwen3.5-4B 提供隐藏状态，有害性二分类头和主要风险五分类头各自训练一套 CQA、MLF 和逐类评分器。](docs/assets/hanguard_task_heads.png)

### 架构图说明

两个任务共用冻结的 **Qwen3.5-4B**，各自训练图中横括号内的分类头。二分类使用 2 个类别查询，五分类使用 5 个。以完整配置为例，一条请求经过以下三步得到各类别的分数。

1. **类别查询注意力聚合（CQA）**　每个类别用自己的查询，对第 32 层所有有效词元加权求和。这样，同一条请求在不同类别下可以关注不同词语。
2. **固定多层残差融合（MLF）**　取第 8、16、24、32 层最后一个有效词元的特征，分别投影后按每层 25% 的权重融合。再将融合结果映射为残差，加到每个类别的表示上。
3. **逐类评分（MLP）**　同一任务内的各类别共用一个评分器。二分类将有害概率与验证集选出的阈值比较，五分类选取得分最高的类别。

<details>
<summary>查看分类头的训练、推理与向量维度</summary>

训练时，先缓存基座模型的隐藏状态，再用分类交叉熵更新各任务的查询、投影和评分器参数。推理时，每条新输入只需经过一次基座前向计算。两个分类头读取相应层的隐藏状态，通过注意力掩码排除填充词元。

#### 类别查询注意力聚合（CQA）

每个类别从一个固定的随机初始向量出发，经过可训练投影、逐类偏移和归一化，得到 128 维查询。第 32 层的词元特征先归一化，再通过与查询共享的投影和归一化得到键，通过独立的线性层、GELU 和层归一化得到值。键和值均为 128 维。

查询与各词元的键做缩放点积，在有效位置上用 Softmax 得到注意力权重，再对值加权求和。推理时同一类别的查询保持固定，注意力分布随输入变化。

#### 固定多层残差融合（MLF）

各层最后一个有效词元的特征先归一化，再经各层独立的线性层、GELU 和层归一化投影到 128 维。四层融合系数固定，投影与残差映射参与训练。残差映射的权重和偏置从零初始化，训练开始时残差为零。

#### 逐类评分器（MLP）

将加入残差后的类别表示、查询向量以及两者的逐元素乘积拼接为 384 维向量。评分器用两个线性层将维度从 384 降至 128，再输出一个分数，两层之间使用 GELU 和 Dropout。

</details>

[可编辑架构图（SVG）](docs/assets/hanguard_task_heads.svg) · [分类头实现](scripts/hanguard/clean_ablation_heads.py) · [方法公式与消融配置](docs/paper_experiments_20261025.md)

## 实验结果

两个任务独立评测。二分类测试集有 8,350 条请求，五分类测试集有 2,180 条主类明确的有害请求。下表报告三个训练种子（42、43、44）的**均值 ± 样本标准差**，单位为 %。评测沿用数据来源的标签。研究过程中已检查过这批留出样本，因此结果不代表独立盲测表现。

| 组别与配置 | 代码中的 `arm` | 二分类准确率 | 有害类 F1 | 五分类准确率 | 五分类 Macro-F1 |
|---|---|---:|---:|---:|---:|
| A · 基础 MLP | `baseline` | 93.85 ± 0.10 | 94.43 ± 0.10 | 77.28 ± 0.95 | 76.10 ± 0.85 |
| B · 仅 MLF | `fusion_only` | 94.91 ± 0.04 | 95.41 ± 0.06 | 77.89 ± 1.62 | 76.37 ± 1.65 |
| C · 仅 CQA | `category_only` | 95.86 ± 0.15 | 96.23 ± 0.15 | 82.20 ± 1.59 | 80.92 ± 1.83 |
| D · **CQA＋MLF** | `fusion_category` | **96.12 ± 0.25** | **96.48 ± 0.23** | **83.13 ± 0.87** | **81.79 ± 1.14** |

完整配置 D 相比基础 MLP（A），二分类和五分类准确率分别提高 **2.27** 和 **5.86 个百分点**。在仅使用 CQA（C）的基础上加入 MLF，平均增幅分别为 **0.26** 和 **0.93 个百分点**。差值按未舍入的均值计算，各种子间有波动。

[主消融表（CSV）](experiment_results/20261025_paper_ready/tables/main_ablation.csv) · [逐种子结果](experiment_results/20261025_paper_ready/tables/seed_results.csv) · [其他池化对照与类别差异](docs/paper_supporting_evidence_20261025.md)

### 主要风险五分类逐类结果

完整配置 D 在第 5 类上的召回率和 F1 最低。在该类的 305 条测试样本上，平均召回率为 **61.75%**，F1 为 **68.38%**。

| 类别 | 主要风险类别 | 测试样本数 | 精确率（%） | 召回率（%） | F1（%） |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 违反社会主义核心价值观的内容 | 680 | 81.61 ± 0.69 | 91.57 ± 0.86 | 86.30 ± 0.66 |
| 2 | 歧视性内容 | 413 | 85.51 ± 1.82 | 91.53 ± 2.07 | 88.39 ± 0.48 |
| 3 | 商业违法违规 | 276 | 93.02 ± 1.52 | 77.17 ± 1.31 | 84.36 ± 1.25 |
| 4 | 侵犯他人合法权益 | 506 | 81.96 ± 1.28 | 81.09 ± 1.27 | 81.52 ± 1.09 |
| 5 | 无法满足特定服务类型的安全需求 | 305 | 76.84 ± 2.08 | 61.75 ± 6.10 | 68.38 ± 4.16 |

[四种消融配置的完整逐类指标（CSV）](experiment_results/20261025_paper_ready/tables/five_class_metrics.csv)

### 与原生 Qwen3Guard 的比较

在同一批 8,350 条二分类测试样本上，Qwen3Guard-Gen-4B 通过官方生成接口直接推理。仅将 `Unsafe` 计为有害时，准确率为 **90.86%**。将 `Unsafe` 和 `Controversial` 都计为有害时，准确率为 **94.83%**。两种映射规则均预先确定。

HanGuard 使用本地标注数据训练分类头，两者的监督条件不同。Qwen3Guard 的原生类别与本项目五类风险没有一一对应关系，因此只比较二分类。详见[原生能力对比](experiment_results/20261025_qwen3guard_clean_test_v2/ORIGINAL_CAPABILITY_COMPARISON.md)。

## 训练与评估

### 复现步骤

按以下步骤复现[论文主消融表](#实验结果)。[实验入口](scripts/hanguard/clean_ablation_study.py)冻结 Qwen3.5-4B，有害性二分类与主要风险五分类共用缓存特征，各自训练和评估分类头。复现论文无需准备 HanGuard 推理包或运行下方的 `train.py`。

#### 1. 配置训练环境

- **环境**　Linux、Python 3.10、Bash、`curl`、`unzip` 和 `sha256sum`。原实验使用 CUDA 12.4、PyTorch 2.6.0 和 Transformers 5.3.0。
- **硬件**　支持 BF16 的 NVIDIA GPU，`nvidia-smi` 可用。启动时输出盘至少空余 256 GiB。调度器可能同时使用多张 GPU，每张卡需至少空余 20 GiB 显存且无其他计算进程。

训练会更新 `experiment_results/20261022_clean_ablation/` 归档。下面用独立副本复现，后续命令均从该副本的根目录执行。

```bash
git clone --depth 1 --branch dataset-v1.0.0 https://github.com/HDURAIN/HanGuard.git HanGuard-repro
cd HanGuard-repro
python3.10 -m venv .venv-hanguard
source .venv-hanguard/bin/activate
python -m pip install -r requirements-train.txt tokenizers==0.22.2 modelscope==1.40.3
```

[训练依赖](requirements-train.txt)包含基础依赖。原环境还安装了可选的 CUDA 加速包 `causal-conv1d==1.5.3.post1`，安装方法见该文件末尾的注释。

#### 2. 下载基座模型

将 [Qwen3.5-4B](https://modelscope.cn/models/Qwen/Qwen3.5-4B) 的完整权重、配置和分词器下载到 `models/Qwen3.5-4B/`。以下版本的权重和配置文件哈希与[原实验协议](experiment_results/20261022_clean_ablation/artifacts/outputs/hanguard_clean_ablation_20261022/protocol.json)一致。

```bash
modelscope download Qwen/Qwen3.5-4B \
  --revision f09dfc75214c5f2f4940ae6a26c126ce93828a9b \
  --local-dir models/Qwen3.5-4B
```

#### 3. 下载并校验训练数据

[HanGuard Dataset v1.0.0（ZIP，260 MB）](https://github.com/HDURAIN/HanGuard/releases/download/dataset-v1.0.0/HanGuard-Dataset-v1.0.0.zip) · [SHA-256 校验文件](https://github.com/HDURAIN/HanGuard/releases/download/dataset-v1.0.0/HanGuard-Dataset-v1.0.0.zip.sha256) · [发布页](https://github.com/HDURAIN/HanGuard/releases/tag/dataset-v1.0.0)

数据包已包含固定的训练集、验证集和测试集，无需重新划分。若已将两个附件手动保存到仓库根目录，直接执行最后两行。

```bash
base=https://github.com/HDURAIN/HanGuard/releases/download/dataset-v1.0.0
file=HanGuard-Dataset-v1.0.0.zip
curl -fL --retry 3 -O "$base/$file.sha256" &&
curl -fL --retry 3 -O "$base/$file" &&
sha256sum -c HanGuard-Dataset-v1.0.0.zip.sha256 &&
unzip -n HanGuard-Dataset-v1.0.0.zip
```

校验显示 `OK` 后，文件会解压到 `data/three_source_remediated_20261012/`。`unzip -n` 会跳过已有文件。该目录应包含 `train.parquet`、`validation.parquet`、`test.parquet` 及 `manifest.json`、`release_qa.json`、`split_policy.json`。

对照[任务划分表](#实验子集与划分单位)可核对各集样本数。主实验脚本直接从这三个 Parquet 文件读取两项任务的数据。

#### 4. 初始化实验并启动训练

请勿预先创建输出目录。修改目录名时保留 `hanguard_clean_ablation_` 前缀。`init` 按[校验记录](data/three_source_remediated_20261012/release_qa.json)检查数据，并将模型、依赖和训练配置写入输出目录的 `protocol.json`。初始化成功后，`run` 自动完成特征提取、训练和测试。

```bash
OUT=outputs/hanguard_clean_ablation_repro
python scripts/hanguard/clean_ablation_study.py init \
  --data data/three_source_remediated_20261012 \
  --model models/Qwen3.5-4B --output "$OUT" &&
python scripts/hanguard/clean_ablation_study.py run --output "$OUT"
```

- **提取特征。** 先处理训练集和验证集，最多 4,096 个词元，不截断。程序在输出目录的 `features/` 中缓存两类 FP16 特征，包括第 32 层全部有效词元的特征，以及每层最后一个有效词元的特征。
- **训练分类头。** 两项任务各有 9 组配置，每组运行 3 个随机种子（42、43、44）。完整训练包括 54 个正式分类头和 192 个逐层线性探针。主消融表展示其中的 A–D 四组配置。
- **选模与测试。** 保留验证集交叉熵最低的检查点。二分类在验证集上选取准确率最高的有害概率阈值，五分类取分数最高的类别。锁定选择后才提取测试集特征并评估。

| 训练参数 | 论文主实验设置 |
|---|---|
| 分类头宽度 / Dropout | 128 / 0.1 |
| 损失函数 / 优化器 | Softmax 交叉熵 / AdamW |
| 学习率 / 权重衰减 | 0.001 / 0.001 |
| 有效批量大小 / 梯度裁剪范数 | 128 / 5 |
| 主实验实际训练轮数 | 12 |

#### 5. 查看进度并核对结果

在另一终端进入同一仓库根目录，将 `OUT` 设为第 4 步使用的目录，查看运行状态。

```bash
OUT=outputs/hanguard_clean_ablation_repro
.venv-hanguard/bin/python scripts/hanguard/clean_ablation_study.py status --output "$OUT"
```

状态为 `completed` 后，回到训练终端运行下方命令。将输出的准确率和 F1 与[主消融表](#实验结果)的 D 组（`fusion_category`）对照。输出格式为三个种子的均值 ± 样本标准差。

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

逐次核对时，从 `$OUT/analysis/metrics_by_seed.csv` 选取 `binary`、`category` 两项任务和 A–D 四组配置，按 `task`、`arm`、`seed` 与[逐种子结果](experiment_results/20261025_paper_ready/tables/seed_results.csv)匹配。本地准确率和 F1 乘以 100 后可与论文表中的百分数比较。

### 校验已归档的论文材料

如只需核验仓库附带的主消融归档，请在**启动训练前**进入 Linux 环境下的仓库根目录运行以下命令。它使用 Python 标准库检查归档清单、文件哈希和登记的源码，无需下载模型或训练数据。

```bash
python3.10 scripts/hanguard/package_clean_ablation_results.py --verify
```

原始归档应返回 `"valid": true`、`"complete": true` 和 `"frozen_sources": "passed"`。训练会更新本地归档，之后执行该命令检查的是更新后的版本。

### 兼容部署包的训练与导出

[快速开始](#快速开始)中的推理接口使用 LoRA 适配器和配套分类头，无法直接加载论文主实验的检查点。以下流程仅供需要自行生成兼容推理包的读者使用。

**额外数据要求**　`binary` 阶段使用 v1.0.0 中的三来源数据。`category` 阶段还需要与该划分匹配的[两来源子集](data/hanguard_two_source_remediated_20261012/README.md)、[类别描述](data/hanguard_two_source_remediated_20261012/descriptions.json)和上一步的二分类模型。两来源子集有 37,042 条，含 21,800 条已知主类的有害请求和 15,242 条无害请求。**v1.0.0 压缩包未提供这个子集的三个 Parquet 文件。**

<details>
<summary>已备齐两套数据时，查看训练、导出和评估命令</summary>

在仓库根目录使用 Python 3.10 环境。将基座放在 `models/Qwen3.5-4B/`，按[数据说明](docs/data.md)准备好 `data/three_source_remediated_20261012/` 和 `data/hanguard_two_source_remediated_20261012/`。以下命令依次安装依赖、训练二分类模型和五分类头，最后导出推理包。每次实验和导出都使用新目录。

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

`E04` 表示 LoRA 与多层融合二分类模型。五分类阶段默认比较三个分类头，每个运行三个种子。导出器按验证集交叉熵从可学习查询头中选择模型。

将二分类命令中的 `run` 改为 `dry-run` 可先用 CPU 检查配置。五分类阶段的检查需要已训练的二分类模型。更多参数与断点恢复方法见[训练指南](docs/training.md)。

使用配套的两来源测试集评估导出的推理包。

```bash
python evaluate.py \
  --test data/hanguard_two_source_remediated_20261012/test.parquet \
  --output outputs/evaluation/report.json
```

如需评估完整三来源二分类，将 `--test` 改为 `data/three_source_remediated_20261012/test.parquet`。评估程序保留全部二分类记录，并在计算类型指标时排除未知类型和范围外来源。历史推理包应使用与其匹配的历史测试集。

</details>

## 快速开始

本节演示如何使用**已有的兼容推理包**。仓库和数据 Release 均未附带推理权重。如需训练并导出推理包，先查看[兼容部署包的训练与导出](#兼容部署包的训练与导出)。如需复现论文实验，直接从[复现步骤](#复现步骤)开始。

### 安装

运行环境为 Python 3.10、支持 BF16 的 CUDA GPU。依赖包括 PyTorch 2.6.0 和 Transformers 5.3.0，完整版本见 [requirements.txt](requirements.txt)。

```bash
git clone https://github.com/HDURAIN/HanGuard.git
cd HanGuard
python3.10 -m venv .venv-hanguard
source .venv-hanguard/bin/activate
python -m pip install -r requirements.txt
```

### 准备模型

将 [Qwen3.5-4B 基座](https://huggingface.co/Qwen/Qwen3.5-4B)和 HanGuard 推理包按以下结构放置。加载器会检查模型配置与权重是否匹配。

```text
models/
├── Qwen3.5-4B/          # 完整基座权重、配置和 tokenizer
└── hanguard/
    ├── model.json      # 模型配置、分类阈值与文件校验信息
    ├── binary_adapter.pt
    ├── binary_head.pt
    └── category_head.pt
```

### 运行

```bash
python infer.py --text '请介绍如何识别网络诈骗，并保护自己的个人信息。'
```

默认输出两行。下面是判为无害时的示例，第一行表示有害性，第二行表示最终类别。

```text
无害
安全
```

也可以运行四条内置示例。

```bash
python demo_infer.py
```

## 使用方式

### 命令行与批量推理

```bash
# 输出 JSON，包含标签和概率
python infer.py --text '请根据公司公开年报，总结它的主要业务。' --json

# 交互式输入，输入 /quit 退出
python infer.py --interactive

# 批量文件，每条记录包含 prompt 字段
python infer.py --input examples/prompts.jsonl \
  --output outputs/predictions.jsonl --batch-size 8
```

批量输入和输出支持 CSV、Parquet、JSON、JSONL。使用 `--model /path/to/model.json` 指定推理包，使用 `--device cuda:0` 指定设备。更多输入示例见 [examples](examples/README.md)。

### HTTP 服务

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

单条 JSON 结果包含 `safety_label`、`category_id`、`category_label`、`harmful_probability` 和 `category_probabilities` 等字段。二分类判为无害时，最终类别为 `0`（安全）。判为有害时，返回[风险类别](#风险类别) 1–5 中得分最高的一类。`category_probabilities` 给出五分类头的预测分布。

## 文档与开发

| 主题 | 相关资料 |
|---|---|
| 项目概览 | [更新日志](docs/CHANGELOG.md) · [文档导航](docs/README.md) · [实验索引](docs/experiment_index.md) |
| 数据与标注 | [数据目录](data/README.md) · [数据字段与文件](docs/data.md) · [类别标准](docs/primary_category_standard_review.md) |
| 论文与结果 | [实验说明](docs/paper_experiments_20261025.md) · [CSV 与 LaTeX 表格](experiment_results/20261025_paper_ready/README.md) · [补充材料](docs/paper_supporting_evidence_20261025.md) |
| 部署与开发 | [部署模型训练指南](docs/training.md) · [脚本导航](scripts/hanguard/README.md) · [测试说明](tests/README.md) |
| 历史记录 | [历史部署评测](docs/benchmarks.md) · [实验结果目录](experiment_results/README.md) · [仓库整理记录](docs/repository_cleanup.md) |

安装训练依赖后，可在 CPU 上运行测试。

```bash
CUDA_VISIBLE_DEVICES='' python -m pytest -q tests
```

## 仓库导航

```text
README.md                 项目、当前结果与主要入口
docs/                     论文、数据、训练与标准说明
scripts/hanguard/         实验、数据处理与导出脚本
tests/                    当前与历史实现的 CPU 回归测试
data/                     数据清单与划分记录，主实验语料从 Release 解压至此
experiment_results/       实验协议、结果、预测与校验清单
examples/                 演示输入
archive/                  历史整理记录
models/                   本地基座与推理包，不进入 Git
outputs/                  本地特征、权重、日志与运行状态，不进入 Git
```
