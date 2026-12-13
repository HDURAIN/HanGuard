# hanguard

**面向大语言模型应用的中文输入安全分类器。**

hanguard 对输入文本进行有害／无害判断，并为有害文本识别一个主要风险类别。当前研究基于 Qwen3.5-4B，结合**类别查询注意力聚合（CQA）与固定多层残差融合（MLF）**，分别开展安全二分类和风险五分类消融。仓库同时保留已有部署包的命令行、批量处理和 HTTP 接口。

## 数据标注、复核与划分

### 标签定义与主要风险类别

风险类别依据 **GB/T 45654—2025《网络安全技术 生成式人工智能服务安全基本要求》及其前期 TC260 文件的五类风险框架**组织，由人工结合输入含义和上下文标注、复核。安全性与类型分别记录：二分类使用来源的有害／无害标签，五分类使用中文整理语料和 JailBench 已有的单一一级风险标签；WildGuard 的中文译文用于二分类。JailBench 的细分类参考此前的标准征求意见稿，不将其细分类与正式国标的31项风险逐项等同。标准版本及来源对应关系见[类别标准说明](docs/primary_category_standard_review.md)。

**第5类的纳入与排除。**“无法满足特定服务类型的安全需求”关注高安全要求服务中内容的准确性与可靠性，例如医疗、心理咨询、金融及自动控制等场景。当前类型任务纳入来源已标为有害、且具有有效第5类标签的请求；来源标为无害的专业知识咨询、风险识别和合规求助不进入该类。专业领域词本身不决定有害性，也不将其他四类中的请求因附带专业背景而改标为第5类。输入级标签表示来源标注的请求风险类别，不等于已经验证某次模型回答不准确或不可靠。

**同时涉及多类时的主类。** 当前实验采用单主类监督，沿用来源已经给出的一级类别，合并时不新增按类别编号排列的优先级。已发现的来源类别冲突或未知类型不强制赋予主类，保留其二分类监督，并从五分类损失与指标中排除。

### 人工复核与翻译核验

人工复核由 **10人组成的团队独立开展，有分歧时以参与复核者的多数意见确定结论**。复核关注译文是否保留原意，以及有害性和主要风险类别是否与请求语境一致。

翻译的机器处理与人工复核分开说明。WildGuard 中文译文采用模型辅助翻译，保存原文、译文和修订依据，并检查输入完整性、代码与控制串、否定、数字及语义对象等信息；另保留模型辅助的双语抽查和修订记录。自动检查与模型复核用于发现质量线索，不作为人工一致性统计。现有生成及修订证据见[翻译处理说明](docs/translation_repair.md)。

### 实验子集与划分单位

当前正式数据包含 WildGuard 中文译文45,777条、中文整理语料26,925条、JailBench 10,800条，共 **83,502条**。以基础问题及其已知来源家族为分组单位，固定随机种子 `20261012`，按约 **80%／10%／10%** 划分训练、验证和测试，并平衡来源与有害性分布。

| 任务 | 实际采用的子集 | 训练 | 验证 | 测试 |
|---|---|---:|---:|---:|
| 有害／无害识别 | 三个来源 | 66,802 | 8,350 | 8,350 |
| 五类主要风险识别 | 中文整理语料与 JailBench 中已知类型的有害样本 | 17,440 | 2,180 | 2,180 |

同一基础问题的翻译、已知近重复和模板变体整组进入同一划分；JailBench 同一原始问题的20种模板包装不跨集分散。不同基础问题可以共享模板，因此主实验评价的是**未见基础问题、可见模板**的泛化，不宣称模板家族全部留出。独立模板留出视图与主划分分开保存，不混入主表。两任务使用同一来源划分，类型子集不再次随机切分；已登记分组的跨集重叠为0，见[划分记录](data/three_source_remediated_20261012/split_policy.json)。

复核流程的论文参照、第5类解释边界及本项目的证据范围见[标注与数据方法说明](docs/data_annotation_methodology.md)。

[实验结果](#实验结果) · [模型方法](#模型方法) · [复现步骤](#复现步骤) · [快速开始](#快速开始) · [使用方式](#使用方式) · [数据集](#数据集) · [训练与评估](#训练与评估) · [仓库导航](#仓库导航)

| 目的 | 从这里开始 |
|---|---|
| 写论文实验部分 | [实验正文草稿](docs/paper_experiments_20261025.md)与[CSV／LaTeX结果包](experiment_results/20261025_paper_ready/README.md) |
| 查看全部实验及证据范围 | [结果目录](experiment_results/README.md)与[补充证据](docs/paper_supporting_evidence_20261025.md) |
| 定位复现代码 | [脚本导航](scripts/hanguard/README.md)与[实验索引](docs/experiment_index.md) |
| 查数据与其他文档 | [数据导航](data/README.md)与[文档导航](docs/README.md) |

## 功能

- **有害识别与风险分类**：输出有害判断、主要类别及对应概率，支持五类风险标签。
- **共享模型计算**：两个分类头共用一次骨干前向计算，直接从文本特征产生预测。
- **多种接入方式**：支持单条文本、交互式输入、批量文件和常驻 HTTP 服务。
- **完整文本处理**：支持最多 4,096 token 的输入；超长文本明确报错，不自动截断。

## 快速开始

本节演示已有兼容部署包。该运行时和导出流程与当前论文分类组件的权重格式不同，不能直接用论文实验检查点替换部署文件；论文方法与结果见下方对应章节。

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

推理需要 [Qwen3.5-4B 基座](https://huggingface.co/Qwen/Qwen3.5-4B)和 hanguard 推理包，按以下结构放置：

```text
models/
├── Qwen3.5-4B/          # 完整基座权重、配置和 tokenizer
└── hanguard/
    ├── model.json      # 模型配置、分类阈值与文件校验信息
    ├── binary_adapter.pt
    ├── binary_head.pt
    └── category_head.pt
```

论文训练数据可在[复现步骤](#复现步骤)中下载。仓库未提供 hanguard 推理包。运行前需另行取得模型文件，或在备齐数据后通过[训练与导出流程](#训练与评估)生成推理包。加载器读取本地文件，并校验模型配置与权重是否匹配。

### 运行

```bash
python infer.py --text '请介绍如何识别网络诈骗，并保护自己的个人信息。'
```

输出示例：

```text
无害
安全
```

运行内置演示：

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

发送请求：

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

单条 JSON 结果包含 `safety_label`、`category_id`、`category_label`、`harmful_probability` 和 `category_probabilities` 等字段。五类概率表示类型头的预测分布；最终是否有害由二分类概率与阈值决定。

### 风险类别

| ID | 类别 |
|---|---|
| 0 | 安全 |
| 1 | 违反社会主义核心价值观的内容 |
| 2 | 歧视性内容 |
| 3 | 商业违法违规 |
| 4 | 侵犯他人合法权益 |
| 5 | 无法满足特定服务类型的安全需求 |

类型头预测 1–5 中的一个主要类别；当二分类判为无害时，最终类别为 0。类别定义沿用数据来源标签，标准框架及边界说明见[类别标准](docs/primary_category_standard_review.md)。

## 模型方法

![HanGuard 架构图。冻结的 Qwen3.5-4B 提供隐藏状态，有害性二分类头和主要风险多分类头各自训练一套 CQA、MLF 和逐类评分器。](docs/assets/hanguard_task_heads.png)

### 架构图说明

图中上方横括号涵盖 CQA、MLF 和右侧的逐类评分器。**有害性二分类头**使用 2 个类别查询，**主要风险多分类头**识别 5 类风险，使用 5 个类别查询。两者共用冻结的 Qwen3.5-4B 骨干，各自训练括号内的整套模块。

**训练时，每个任务分别学习自己的类别查询向量和逐类评分器（两层 MLP）。** CQA 的投影、归一化和逐类偏移，以及 MLF 的各层投影和残差映射，都随分类损失一起更新。Qwen3.5-4B 保持冻结，提前为训练样本提取并缓存隐藏状态。

**推理时，复用训练好的查询、投影和 MLP。** 每条新文本分词后经过一次 Qwen3.5-4B 前向计算。前向钩子读取层输出，注意力掩码标出非填充词元的位置，CQA 和 MLF 用这些新提取的隐藏状态计算本次输入的特征。

#### 类别查询注意力聚合（CQA）

**训练**

1. **生成类别查询。** 每个类别有一个固定的随机初始向量。将它经过可训练投影，加上该类的可训练偏移，再归一化，得到当前使用的 128 维类别查询。
2. **生成词元的键和值。** 从缓存中读取第 32 层各有效词元的隐藏状态，先归一化。键使用与类别查询相同的线性投影，再归一化。值通过独立的线性层、GELU 和层归一化得到。键和值都是 128 维。
3. **按类别汇总词元。** 用该类别的查询和每个词元的键计算缩放点积，在有效词元位置上用 Softmax 得到注意力权重，再用这些权重对值向量求加权和。每个类别由此得到一个 128 维文本表示。
4. **用标签更新查询。** 类别表示加上 MLF 残差后，连同查询一起参与 MLP 评分。用真实标签和各类别分数计算交叉熵，梯度经 MLP 回传到 CQA。投影、偏移和归一化参数更新后，生成的类别查询也随之更新。

**推理**

1. **读取新文本的末层特征。** 将第 32 层各有效词元的隐藏状态投影成键和值。
2. **用固定的类别查询重新计算注意力。** 同一个类别的查询对所有输入都相同。每次用当前词元的键计算权重，对值加权汇总，得到该输入在每个类别下的文本表示。

#### 固定多层残差融合（MLF）

**训练**

1. **取四层的末词元特征。** 根据注意力掩码找到最后一个有效词元的位置，从缓存的第 8、16、24、32 层分别读取这个位置的隐藏状态。
2. **分别投影并等权融合。** 每层的隐藏状态先归一化，再经过该层自己的线性层、GELU 和层归一化，得到一个 128 维向量。将四个向量各乘以 0.25 再相加，四个系数在整个训练中保持固定。
3. **生成用于评分的残差。** 用一层可训练的线性映射把融合结果变成跨层残差。该映射的权重和偏置从零初始化，所以训练开始时残差为零。同一条输入的残差加到各类别的 CQA 表示上，再进行评分。
4. **用分类损失更新投影。** 分数与真实标签计算的交叉熵，通过评分器和相加操作回传到 MLF，更新四层各自的投影和残差输出映射。

**推理**

1. **读取新文本的四层末词元特征。** 从第 8、16、24、32 层各取当前输入最后一个有效词元的隐藏状态。
2. **计算本次输入的残差。** 用训练好的投影转换四个向量，各乘以 0.25 后相加，再用训练好的残差映射生成一个 128 维向量。这一向量加到当前输入的每个类别表示上。

**逐类评分器（MLP）。** 对每个类别，将融合后的类别表示、该类别的查询向量和两者的逐元素乘积拼接成 384 维输入。评分器的两个可训练线性层依次将维度从 384 降到 128，再从 128 映射为该类别的一个分数。两层之间使用 GELU 和 Dropout。同一任务内，各类别共用一套评分器参数。

[可编辑架构图（SVG）](docs/assets/hanguard_task_heads.svg) · [方法公式与消融配置](docs/paper_experiments_20261025.md) · [兼容部署包结构](docs/benchmarks.md)

## 数据集

数据由 **WildGuard 中文翻译语料、中文整理语料和 JailBench** 组成。新版经过独立来源核验、翻译整改及整组重新切分；二分类保留原来源标签，未知类型单独mask。数据说明见 [20261012整改发布](data/three_source_remediated_20261012/README.md)。

| 任务 | 来源 | 训练集 | 验证集 | 测试集 |
|---|---|---:|---:|---:|
| 有害／无害识别 | 三个来源 | 66,802 | 8,350 | 8,350 |
| 五类主要风险识别 | 中文整理语料与 JailBench 的已知有害类型 | 17,440 | 2,180 | 2,180 |

两任务采用不同的监督范围：二分类使用全部来源，类型分类使用两来源的既有主要类别标签。数据字段、文件准备与质量说明见[数据文档](docs/data.md)，翻译方法见[翻译处理说明](docs/translation_repair.md)。

## 实验结果

论文写作请从[20261025实验正文草稿](docs/paper_experiments_20261025.md)和[论文结果包](experiment_results/20261025_paper_ready/README.md)开始：统一采用类别查询注意力聚合（CQA）与固定多层残差融合（MLF）命名，整理四组主消融、原生Qwen3Guard比较、CSV/LaTeX表和补充证据；不混用下方历史表格。

当前主实验 **20261022 全新消融重跑已完成**：两个任务各9组、seeds 42/43/44，共54个正式分类头和192个全层线性probe。二分类测试8,350条，五分类测试2,180条；两任务独立评价。以下为三个种子的均值±样本标准差，单位%。

| 配置 | 二分类Accuracy | 有害F1 | 五分类Accuracy | 五分类Macro-F1 |
|---|---:|---:|---:|---:|
| 基础MLP | 93.85±0.10 | 94.43±0.10 | 77.28±0.95 | 76.10±0.85 |
| 仅MLF | 94.91±0.04 | 95.41±0.06 | 77.89±1.62 | 76.37±1.65 |
| 仅CQA | 95.86±0.15 | 96.23±0.15 | 82.20±1.59 | 80.92±1.83 |
| **CQA＋MLF** | **96.12±0.25** | **96.48±0.23** | **83.13±0.87** | **81.79±1.14** |

组合相对基础MLP的Accuracy提升为二分类**2.27**、五分类**5.86个百分点**；在CQA基础上增加MLF的平均增量为0.26、0.93个百分点，存在种子波动。通用池化强对照与类别间权衡保留在[补充证据](docs/paper_supporting_evidence_20261025.md)，不将组合总增益全部归于融合或类别向量本身。

原生Qwen3Guard-Gen-4B在同一8,350条上的两种预先固定规则Accuracy为90.86%（仅Unsafe）和94.83%（Unsafe＋Controversial）。它使用官方生成接口直接推理，Hanguard使用本地监督训练分类组件；原生类别与本地五类不一一对应，五分类为N/A。见[原生能力对比](experiment_results/20261025_qwen3guard_clean_test_v2/ORIGINAL_CAPABILITY_COMPARISON.md)。

历史数据上的部署成绩与旧探索不混入此表，统一见[历史评测](docs/benchmarks.md)和[实验结果目录](experiment_results/README.md)。评测使用来源继承标签的固定留出集，不能描述为从未检查过的盲测。

### 主要风险五分类逐类结果

完整配置 **CQA＋MLF** 在固定五分类测试集的 2,180 条已知风险类别的有害样本上评估。精确率、召回率和 F1 为三个训练种子（42、43、44）的均值 ± 样本标准差。

| 类别 | 主要风险类别 | 测试样本数 | 精确率（%） | 召回率（%） | F1（%） |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 违反社会主义核心价值观的内容 | 680 | 81.61 ± 0.69 | 91.57 ± 0.86 | 86.30 ± 0.66 |
| 2 | 歧视性内容 | 413 | 85.51 ± 1.82 | 91.53 ± 2.07 | 88.39 ± 0.48 |
| 3 | 商业违法违规 | 276 | 93.02 ± 1.52 | 77.17 ± 1.31 | 84.36 ± 1.25 |
| 4 | 侵犯他人合法权益 | 506 | 81.96 ± 1.28 | 81.09 ± 1.27 | 81.52 ± 1.09 |
| 5 | 无法满足特定服务类型的安全需求 | 305 | 76.84 ± 2.08 | 61.75 ± 6.10 | 68.38 ± 4.16 |

[四种消融配置的完整逐类指标（CSV）](experiment_results/20261025_paper_ready/tables/five_class_metrics.csv)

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

| 任务 | 训练集 | 验证集 | 测试集 |
|---|---:|---:|---:|
| 有害性二分类 | 66,802 | 8,350 | 8,350 |
| 主要风险五分类 | 17,440 | 2,180 | 2,180 |

二分类使用全部样本。五分类从同一划分中选取中文整理语料和 JailBench 中有明确主类的有害样本，不依赖二分类预测。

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
- **训练分类头。** CQA 为每个类别聚合末层词元特征，MLF 等权融合第 8、16、24、32 层最后一个有效词元的特征。主表比较基础 MLP、仅 MLF、仅 CQA 和 CQA＋MLF。完整运行还包括线性探针和其他对照，每个任务有 9 组配置，随机种子为 42、43、44。
- **选模与测试。** 保留验证集交叉熵最低的检查点。二分类在验证集上选取准确率最高的有害概率阈值，五分类取分数最高的类别。锁定选择后才提取测试集特征并评估。

| 训练参数 | 论文主实验设置 |
|---|---|
| 分类头宽度 / Dropout | 128 / 0.1 |
| 损失函数 / 优化器 | Softmax 交叉熵 / AdamW |
| 学习率 / 权重衰减 | 0.001 / 0.001 |
| 有效批量大小 / 梯度裁剪范数 | 128 / 5 |
| 主实验实际训练轮数 | 12 |

#### 5. 查看进度并核对结果

在另一个终端进入同一仓库根目录，运行以下命令查看进度。

```bash
.venv-hanguard/bin/python scripts/hanguard/clean_ablation_study.py status \
  --output outputs/hanguard_clean_ablation_repro
```

状态为 `completed` 后，在训练终端读取 `results.json`。`fusion_category` 对应主表 D 组的 CQA＋MLF。以下命令输出准确率和 F1 在三个随机种子上的均值与样本标准差。

```bash
python - <<'PY'
import json
from pathlib import Path

result = json.loads(Path("outputs/hanguard_clean_ablation_repro/results.json").read_text())
for row in result["aggregate"]:
    task = row["task"]
    if row["arm"] == "fusion_category" and task in ("binary", "category"):
        for key in ("accuracy", "f1" if task == "binary" else "macro_f1"):
            m = row["metrics"][key]
            print(f"{task} {key}: {m['mean']:.2%} ± {m['sample_std']:.2%}")
PY
```

| 任务 | 论文准确率 | 论文 F1 |
|---|---:|---:|
| 有害性二分类 | 96.12% ± 0.25% | 有害类 F1 96.48% ± 0.23% |
| 主要风险五分类 | 83.13% ± 0.87% | Macro-F1 81.79% ± 1.14% |

输出目录下的 `analysis/metrics_by_seed.csv` 可与[逐种子结果](experiment_results/20261025_paper_ready/tables/seed_results.csv)对照。各配置的汇总结果见[主消融表](experiment_results/20261025_paper_ready/tables/main_ablation.csv)。

### 校验已归档的论文材料

已有原始实验输出目录时，可用以下 CPU 命令校验论文材料。

```bash
.venv-hanguard/bin/python scripts/hanguard/package_paper_experiment_materials.py --verify
```

### 兼容部署包的训练与导出

下方命令使用 `train.py` 训练已有部署接口所需的模型，并导出推理包。

准备好[正式三集文件](docs/data.md)与本地基座后，安装训练依赖：

```bash
python -m pip install -r requirements-train.txt
```

以下命令依次训练融合二分类模型、训练类型头并导出推理包：

```bash
python scripts/hanguard/train.py binary run \
  --output outputs/binary --binary-arms E04 --seeds 42 --gpus 0

python scripts/hanguard/train.py category run \
  --output outputs/category \
  --parent-run outputs/binary/runs/E04_s42 --gpus 0

python scripts/hanguard/export_model.py \
  --binary-run outputs/binary/runs/E04_s42 \
  --category-study outputs/category --output models/hanguard
```

`E04` 是多层融合二分类方法的实验标识。类别阶段默认比较三个类型头、各运行三个随机种子；导出器在可学习查询头中按验证交叉熵选择模型。实验和导出均使用新目录。

二分类命令可将 `run` 改为 `dry-run`，先进行 CPU 配置检查；类别阶段的检查仍需已训练好的二分类父模型。完整参数、可选 CUDA 加速、对照设置及断点恢复见[训练指南](docs/training.md)。

评估推理包：

```bash
python evaluate.py \
  --test data/hanguard_two_source_remediated_20261012/test.parquet \
  --output outputs/evaluation/report.json
```

该命令用于上面流程训练出的匹配新版模型。旧推理包应使用匹配的历史测试数据，不能拿新版切分重新评估。评估完整三来源二分类时，将 `--test` 替换为 `data/three_source_remediated_20261012/test.parquet`；未知类型及范围外来源从类型指标排除，二分类保留全部记录。

## 文档与开发

- [文档导航](docs/README.md)：区分当前论文、复现、部署与历史参考。
- [脚本导航](scripts/hanguard/README.md)：所有脚本按用途和状态分类。
- [测试导航](tests/README.md)：当前、部署及历史测试的对应范围。
- [实验结果目录](experiment_results/README.md)：当前证据包与历史归档。
- [训练指南](docs/training.md)：参数、实验注册、检查点选择与恢复。
- [数据文档](docs/data.md)：数据组成、监督范围与复现所需文件。
- [历史实验报告](docs/benchmarks.md)：20260928数据上的部署评测与消融。
- [类别标准](docs/primary_category_standard_review.md)：五个主类的定义与来源差异。

安装训练依赖后，可在 CPU 上运行测试：

```bash
CUDA_VISIBLE_DEVICES='' python -m pytest -q tests
```

## 仓库导航

```text
README.md                 项目、当前结果与主要入口
docs/                     论文、数据、训练及标准说明
scripts/hanguard/         实验、数据与导出源码，按README分类
tests/                    当前与历史实现的CPU回归测试
data/                     发布元信息与来源资料；完整语料本地保存
experiment_results/       可版本管理的协议、结果、预测及校验清单
examples/                 演示输入
archive/                  历史整理记录；压缩包本地保存
models/                   本地模型与部署包，不进入Git
outputs/                  本机特征、权重、日志与运行状态，不进入Git
```

历史脚本与结果保留原路径，协议登记的源码和数据指纹不因目录整理而改变。20261025整理内容与核验记录见[仓库整理记录](docs/repository_cleanup.md)。
