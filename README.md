# HanGuard 探索分支

**研究方向 · 基座模型微调与分类头联合训练**

我们计划在相同的数据划分和评估条件下，研究基座微调能否改善中文请求的有害性判别和主要风险类别识别，同时比较各方案的训练时间和峰值显存。

> **当前进展**　已保留论文基线及其评估代码。联合训练尚未实现，暂无新模型权重或实验结果。现有训练命令运行的是冻结基座的论文方案。

[论文复现指南](https://github.com/HDURAIN/HanGuard/blob/paper-v1.0.1/README.md#复现步骤) · [固定数据划分](https://github.com/HDURAIN/HanGuard/tree/dataset-v1.0.0) · [项目首页](https://github.com/HDURAIN/HanGuard) · [旧版 LoRA 部署归档](https://github.com/HDURAIN/HanGuard/tree/legacy-lora-20261019)

## 对照设计

计划沿用论文完整模型的分类头结构，分别在二分类和五分类任务上比较四种参数更新方式。每个任务的损失用于更新对应分类头和该方案允许训练的基座参数。

| 方案 | 训练时更新的参数 | 进展 |
|---|---|---|
| 冻结基座 | 仅更新分类头 | 论文基线，已完成 |
| LoRA 微调 | 指定模块的低秩适配器与分类头，原始基座权重保持冻结 | 计划中 |
| 部分层微调 | 选定的基座层与分类头 | 计划中 |
| 全参数微调 | 全部基座参数与分类头 | 计划中 |

论文版先提取并缓存冻结基座的特征，再训练分类头。联合训练时，基座或适配器的参数会变化，需要在训练过程中重新计算特征并保留梯度。直接复用论文版的静态特征缓存无法更新这些参数。

## 论文基线

下表只列出[论文 D 组（CQA + MLF）](https://github.com/HDURAIN/HanGuard/blob/paper-v1.0.1/README.md#消融实验)的三次训练均值。二分类以有害类计算 F1，五分类使用宏平均 F1。

| 任务 | 测试样本数 | 准确率 | F1 |
|---|---:|---:|---:|
| 有害性二分类 | 8,350 | 96.12% | 96.48% |
| 主要风险五分类 | 2,180 | 83.13% | 81.79% |

[各随机种子结果](experiment_results/20261025_paper_ready/tables/seed_results.csv) · [消融实验汇总](experiment_results/20261025_paper_ready/tables/main_ablation.csv) · [分类头实现](scripts/hanguard/clean_ablation_heads.py)

## 实验计划

- [ ] 沿用论文的数据划分和训练种子 42、43、44，分别记录两项任务的结果。仅使用验证集选择训练配置、检查点和二分类阈值。
- [ ] 先验证 LoRA 与分类头的联合训练，检查梯度、可训练参数和断点恢复。记录适配模块、秩和学习率等设置。
- [ ] 在相同硬件条件下评估部分层微调和全参数微调的可行性。记录设备型号、批量大小、可训练参数量、总耗时和单卡峰值显存，冻结基座方案另列特征提取耗时。
- [ ] 汇总三个种子的均值与标准差，比较准确率、F1 和各风险类别的召回率，并公开运行命令、配置和结果。

## 复现论文基线

如需复现论文中的实验结果，请使用 [`paper-v1.0.1`](https://github.com/HDURAIN/HanGuard/tree/paper-v1.0.1) 和[主实验数据包](https://github.com/HDURAIN/HanGuard/releases/tag/dataset-v1.0.0)。论文版的显存要求仅适用于已记录的实验。联合训练的资源需求有待实测。

[配置环境](https://github.com/HDURAIN/HanGuard/blob/paper-v1.0.1/README.md#1-配置训练环境) · [断点续训](https://github.com/HDURAIN/HanGuard/blob/paper-v1.0.1/README.md#断点续训) · [校验公开结果](https://github.com/HDURAIN/HanGuard/blob/paper-v1.0.1/README.md#校验公开结果) · [补充实验](https://github.com/HDURAIN/HanGuard/blob/paper-v1.0.1/README.md#补充实验)
