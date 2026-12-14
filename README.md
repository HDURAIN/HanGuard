# HanGuard 旧版 LoRA 训练与部署

> **历史归档 · `legacy-lora-20261019`**
> 本版保留两阶段 LoRA 训练、推理包导出、命令行和 HTTP 接口，供已使用这套流程的读者查阅。该方案已停止维护。复现论文请直接使用 [`paper-v1.0.1`](https://github.com/HDURAIN/HanGuard/blob/paper-v1.0.1/README.md#复现步骤)。

旧版先联合训练 LoRA 适配器和有害性二分类头，再冻结适配后的基座，训练主要风险五分类头。推理时，只有判为有害的请求才会被赋予风险类别。**论文版两个分类头使用原始冻结基座，检查点与本版推理包不兼容。**

[已有推理包](#推理与部署) · [重新训练与导出](#训练与导出) · [断点续训](#断点续训) · [归档范围](#归档范围)

## 环境准备

请按标签检出旧版，避免默认分支缺少 `train.py`、`infer.py` 等历史入口。以下示例使用 Linux、Bash、Python 3.10 和支持 BF16 的 NVIDIA GPU。

```bash
git clone --depth 1 --branch legacy-lora-20261019 https://github.com/HDURAIN/HanGuard.git HanGuard-legacy
cd HanGuard-legacy
python3.10 -m venv .venv-hanguard
source .venv-hanguard/bin/activate
python -m pip install -r requirements.txt
```

## 推理与部署

**基座权重和训练好的推理包需自行准备。** 若已有完整推理包，可跳过训练。若要从头训练，请先核对[所需数据](#训练与导出)。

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

示例配置默认支持最多 4,096 个词元，实际以推理包 `model.json` 中的 `max_tokens` 为准。输入超长时，程序会报错，不会自动截断文本。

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

## 训练与导出

| 阶段 | 训练内容 | 输入要求 |
|---|---|---|
| `binary` | LoRA 适配器和二分类头 | [三来源数据](https://github.com/HDURAIN/HanGuard/releases/tag/dataset-v1.0.0)，放入 `data/three_source_remediated_20261012/` |
| `category` | 冻结上一步的适配器和基座，训练五分类头 | 二分类父模型、[类别描述](data/hanguard_two_source_remediated_20261012/descriptions.json)及[两来源子集](data/hanguard_two_source_remediated_20261012/README.md) |

**旧版五分类需要额外文件。** 请在 `data/hanguard_two_source_remediated_20261012/` 下准备与二分类相同划分的 `train.parquet`、`validation.parquet` 和 `test.parquet`。子集含 21,800 条有明确主类的有害请求和 15,242 条无害请求。文件的 SHA-256 必须与[原核验报告](data/hanguard_two_source_remediated_20261012/release_qa.json)中的 `split_sha256` 一致。公开的主实验数据包未单独提供这三个文件。仅凭公开附件无法按原流程完成旧版两阶段训练。

准备好输入后，先安装[训练依赖](requirements-train.txt)，在仓库根目录执行以下示例。请为新任务使用未占用的输出目录。示例在 GPU 0 上使用 E04 配置和种子 42 训练二分类父模型。

```bash
python -m pip install -r requirements-train.txt
python scripts/hanguard/train.py binary run \
  --output outputs/binary --binary-arms E04 --seeds 42 --gpus 0
```

二分类成功后，指定对应的父模型，训练五分类头。两阶段都完成后再导出推理包。

```bash
python scripts/hanguard/train.py category run \
  --output outputs/category \
  --parent-run outputs/binary/runs/E04_s42 --gpus 0 &&
python scripts/hanguard/export_model.py \
  --binary-run outputs/binary/runs/E04_s42 \
  --category-study outputs/category --output models/hanguard
```

[训练指南](docs/training.md)列出了 `dry-run`、预检、分类头选择和父模型匹配要求。使用与推理包匹配的测试集时，可运行以下评估命令。

```bash
python evaluate.py \
  --test data/hanguard_two_source_remediated_20261012/test.parquet \
  --output outputs/evaluation/report.json
```

## 断点续训

旧版 `train.py` 对已注册的任务要求显式传入 `--resume`。确认原训练进程和子进程均已退出，在原代码、数据及父模型未变的条件下，只执行与中断阶段对应的命令。以下以二分类为例。

```bash
python scripts/hanguard/train.py binary run --output outputs/binary --resume
```

恢复五分类时，使用 `category run --output outputs/category --resume`。两阶段都沿用注册时的设置。论文版训练入口使用[另一套续训命令](https://github.com/HDURAIN/HanGuard/blob/paper-v1.0.1/README.md#断点续训)。

## 风险类别

`0` 表示无害。对于判为有害的请求，`category_id` 的 1 至 5 依次表示违反社会主义核心价值观的内容、歧视性内容、商业违法违规、侵犯他人合法权益、无法满足特定服务类型的安全需求。

## 归档范围

标签日期取自[2026 年 10 月 19 日的实验记录](experiment_results/20261019_fusion_ablation/README.md)，当时的研究主线已转向冻结原始基座。代码来自 [2026 年 12 月 14 日整理前的快照](https://github.com/HDURAIN/HanGuard/tree/e3763e605fde844c9493aab30f404c0a4a85eadd)，同时保留当时的论文实验材料。各项结果应结合对应的数据划分和评测协议解读。

[历史实验索引](docs/experiment_index.md) · [早期整理记录](archive/README.md) · [项目首页](https://github.com/HDURAIN/HanGuard)
