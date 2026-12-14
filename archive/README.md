# 历史版本

当前论文的训练及评估请使用[论文复现说明](../README.md#复现步骤)。历史实现通过 Git 标签保留，原有文件路径、相互引用及实验记录可在对应版本中查阅。

| 版本 | 内容 |
|---|---|
| [`legacy-lora-20261019`](https://github.com/HDURAIN/HanGuard/tree/legacy-lora-20261019) | 早期 LoRA 训练、导出与推理服务、旧测试、研究记录及当时的论文实验代码。 |
| [`dataset-v1.0.0`](https://github.com/HDURAIN/HanGuard/releases/tag/dataset-v1.0.0) | 主实验数据发布页。复现新版时使用该页的数据附件，代码版本见[复现步骤](../README.md#复现步骤)。 |

LoRA 归档标签的日期取自[2026 年 10 月 19 日的实验记录](https://github.com/HDURAIN/HanGuard/blob/legacy-lora-20261019/experiment_results/20261019_fusion_ablation/README.md)。当时的研究主线已转向冻结原始基座、仅训练分类头。归档保留的是 2026 年 12 月 14 日整理前的代码快照（`e3763e6`）。

## 查阅旧版

[旧版训练指南](https://github.com/HDURAIN/HanGuard/blob/legacy-lora-20261019/docs/training.md) · [部署说明](https://github.com/HDURAIN/HanGuard/blob/legacy-lora-20261019/README.md#推理与部署) · [实验记录](https://github.com/HDURAIN/HanGuard/tree/legacy-lora-20261019/experiment_results) · [早期整理记录](https://github.com/HDURAIN/HanGuard/blob/legacy-lora-20261019/archive/README.md)

如需单独查阅旧版，可在另一个目录中检出对应标签。

```bash
git clone --depth 1 --branch legacy-lora-20261019 https://github.com/HDURAIN/HanGuard.git HanGuard-legacy
```

旧版先训练 LoRA 适配器和二分类头，再冻结适配后的基座训练五分类头。旧推理包与本版冻结基座的分类头格式不同，评测结果也应按各自数据和协议解读。标签只保留当时已提交的文件，未公开的模型权重、缓存、服务器备份及旧版专用数据不随标签提供。继续中断任务时请使用启动该任务的原目录和原代码版本。
