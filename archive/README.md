# 版本与归档

复现论文请使用 [`paper-v1.0.1` 的训练指南](https://github.com/HDURAIN/HanGuard/blob/paper-v1.0.1/README.md#复现步骤)和 [`dataset-v1.0.0` 的数据附件](https://github.com/HDURAIN/HanGuard/releases/tag/dataset-v1.0.0)。后续研究见[探索分支](https://github.com/HDURAIN/HanGuard/tree/experimental)。

## 标签与提交号

2026 年 12 月 14 日，三个标签分别更新了说明文档，训练代码、数据清单和实验结果均保持原样。下表列出本次调整前后的提交。已下载旧版本的读者可以继续使用原目录。中断的实验请在原环境和原检出版本下恢复。

| 标签 | 用途 | 调整前 | 调整后 |
|---|---|---|---|
| `paper-v1.0.1` | 论文训练与评估 | [`5bc34b3`](https://github.com/HDURAIN/HanGuard/tree/5bc34b353e933475307ebc4c1fda5b2bc339411f) | [`1906ff2`](https://github.com/HDURAIN/HanGuard/tree/1906ff2acae888a4934039805f7618aa603840a8) |
| `dataset-v1.0.0` | 数据下载与校验 | [`80aff54`](https://github.com/HDURAIN/HanGuard/tree/80aff548749f1193ca3af1e20d5ad781b0248d9d) | [`09e56d9`](https://github.com/HDURAIN/HanGuard/tree/09e56d9dab5194225f03a8d0530f7aab9a1f7e4b) |
| `legacy-lora-20261019` | 旧版 LoRA 训练与部署 | [`e3763e6`](https://github.com/HDURAIN/HanGuard/tree/e3763e605fde844c9493aab30f404c0a4a85eadd) | [`b2d4d07`](https://github.com/HDURAIN/HanGuard/tree/b2d4d074d672705e8da0a854a54c39fed30a3962) |

可在仓库根目录用 `git rev-parse HEAD` 记录完整提交号。数据包请按[数据说明](https://github.com/HDURAIN/HanGuard/tree/dataset-v1.0.0)校验。GitHub 自动生成的源码压缩包随文档更新，两个已上传的数据附件保持不变。

## LoRA 归档日期

[2026 年 10 月 19 日的实验记录](https://github.com/HDURAIN/HanGuard/blob/legacy-lora-20261019/experiment_results/20261019_fusion_ablation/README.md)明确采用冻结原始基座的研究路线。标签以该日期命名，保留了 2026 年 12 月 14 日仓库整理前的训练、导出、推理和实验代码。旧版入口已统一为 [`legacy-lora-20261019`](https://github.com/HDURAIN/HanGuard/tree/legacy-lora-20261019)。

## 查阅旧版

[旧版训练指南](https://github.com/HDURAIN/HanGuard/blob/legacy-lora-20261019/docs/training.md) · [部署说明](https://github.com/HDURAIN/HanGuard/blob/legacy-lora-20261019/README.md#推理与部署) · [实验记录](https://github.com/HDURAIN/HanGuard/tree/legacy-lora-20261019/experiment_results) · [早期整理记录](https://github.com/HDURAIN/HanGuard/blob/legacy-lora-20261019/archive/README.md)

如需单独查阅旧版，可在另一个目录中检出对应标签。

```bash
git clone --depth 1 --branch legacy-lora-20261019 https://github.com/HDURAIN/HanGuard.git HanGuard-legacy
```

旧版先训练 LoRA 适配器和二分类头，再冻结适配后的基座训练五分类头。旧推理包与本版冻结基座的分类头格式不同，评测结果也应按各自数据和协议解读。标签只保留当时已提交的文件，未公开的模型权重、缓存、服务器备份及旧版专用数据不随标签提供。继续中断任务时请使用启动该任务的原目录和原代码版本。
