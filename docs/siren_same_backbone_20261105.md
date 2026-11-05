# SIREN 同骨干方法对照

本轮训练、六头常规测试、7,000条扰动评测及独立归档核验已全部完成，见[结果与结论边界](siren_same_backbone_results_20261105.md)和[数值证据包](../experiment_results/20261105_siren_same_backbone/)。下文保留实际登记的方法与预算。

本轮在与主四组消融相同的冻结 Qwen3.5-4B、数据划分和任务范围上，重新训练 SIREN 的神经元筛选与加权拼接检测组件。安全二分类和风险五分类各 seed 42、43、44，共六个最终分类头。它用于方法层面的比较，与已完成的原生 SIREN-Qwen3-4B 外部模型评测分开报告。

本机输出为 `outputs/hanguard_siren_same_backbone_20261105/`；父实验为 `outputs/hanguard_clean_ablation_20261022/`。20261026 的三方法适配队列保持停止，不恢复其中的 CAML 或 Query2Label，也不使用其残差均值或检查点。

## 数据与任务

| 任务 | 训练 | 验证 | 测试 |
|---|---:|---:|---:|
| 安全二分类 | 66,802 | 8,350 | 8,350 |
| 风险五分类 | 17,440 | 2,180 | 2,180 |

沿用父实验的来源、标签和五分类资格，不修改划分或按结果删样本。五分类独立评价已知类型的有害样本，不先经过二分类预测筛选。本轮是已经查看过父实验测试结果后的方法对照，不称整个项目从未查看过测试集。

## SIREN 表征与检测组件

固定作者支持的 `mlp_mean` 分支：对32层完整 MLP 输出，逐样本切取有效词元，以 BF16 求均值，再以 FP16 保存；不追加归一化。极小数值在转换为 FP16 时可能发生舍入或下溢，不能称为严格无损存储。作者代码也支持残差均值分支，原生发布模型选用的是 MLP 分支。本轮沿用作者训练 hook 的均值计算，不能声称与原生运行时的 masked-sum 路径或作者 FP32 存储结果逐位相同。

特征提取复用父实验 token IDs、完整微批与 padding 形状，逐批比较全部层末词元及末层全部有效词元，要求逐位相同。最大词元批、最大 attention 批和最短批先重复校准；数值不一致停止排查。显存不足只调整资源等待，不拆分原批次来通过数值检查。

二分类逐层稀疏 probe 使用单 logit BCE、Adam，学习率0.01、batch256，权重和 bias 均施加 `1/C` 的 L1。每层独立在 C=200/500/1000 中按验证集逐来源平均 Macro-F1 选择；最多500轮，patience50。五分类扩展为 softmax CE，坐标重要性采用类别中心化系数的 L2 范数；这属于本地五分类扩展。

每层按累计重要性达到 η 的最小坐标集合筛选神经元；层权重由验证集逐来源平均 Macro-F1 做 min-max 缩放，下限0.1，同分时全部为0.1。对所选坐标加权后跨层拼接，再接 ReLU MLP。最佳状态使用独立拷贝保存。

## 选参与训练

仅 seed42 比较以下三个 MLP 设置与 η=0.6/0.9 的组合，每任务六个候选；按验证集逐来源平均 Macro-F1 选配置，同分以验证 CE 区分。学习率均为0.001。

| 隐藏层宽度 | 各隐藏层 dropout |
|---|---|
| 512、512 | 0.2、0.2 |
| 1024、256 | 0.3、0.3 |
| 1536、64、64 | 0.201003、0.428764、0.348297 |

最终 MLP 使用 Adam、weight decay 0.0001，有效 batch8192，以128条微批累积梯度；最多256轮，patience10，至少12轮。保留独立验证集，不合并训练与验证。这个有限候选搜索与作者完整 Optuna 搜索的预算不同，不能称完整复现论文全部训练设置。

seed43、44 沿用选定的 η 和 MLP 配置，独立拟合 probe、选择神经元与训练 MLP。二分类阈值只按验证集 Accuracy 选择，另报固定0.5辅助结果。最终均值和标准差来自三个种子，不挑最高种子。

## 测试锁与运行

六个正式头及两个任务配置全部选定，并绑定检查点、验证预测、配置与选择记录 SHA 后，才提取测试均值并评价。测试后不追加候选或调整阈值。代码、模型、数据和父缓存身份均在推理前登记；大缓存使用已有完整 SHA 收据及重新核对的强文件身份。

队列复用已授权的显存预算共享策略，以 GPU UUID 隔离、记录进程出生身份。均值提取上限20 GiB，资源较紧时可尝试12 GiB，均保留8 GiB入场余量；分类组件上限4 GiB，必要时升到8 GiB，另留4 GiB。OOM 不改变数据或批次，其他用户进程不被终止。数值或收据不一致时停止队列；全部完成后自动汇总。

```bash
# 查询已有状态，不启动训练
.venv-hanguard/bin/python scripts/hanguard/siren_same_backbone_study.py status

# 当前迁移后的恢复入口；先确认没有仍存活的本轮协调器或worker
.venv-hanguard/bin/python scripts/hanguard/siren_same_backbone_migrate.py run \
  --output outputs/hanguard_siren_same_backbone_20261105 \
  --request outputs/hanguard_siren_same_backbone_20261105/migration_request.json
```

当前登记前 CPU 检查共38项通过：特征19项、训练13项、调度6项。完整运行状态以 `queue_state.json`、特征收据和六个 `test_results.json` 为准，不能把这份方案当成完成成绩。

用户随后明确要求将GPU0任务迁至GPU7。迁移已完成：已提交分块复用，GPU3保持原任务，GPU7重复校准并续跑；后续主队列及扰动队列均排除GPU0。针对GPU7本次提取，操作记录采用16 GiB显存上限和2 GiB入场余量，实测原批次校准峰值reserved为14.69 GiB。该资源覆盖与用户指令、进程出生身份、源码SHA一同保存在 `migration_request.json` 和 `migration_operation.json`；冻结算法、数据和批次形状未改变。不要绕过迁移入口直接重启不含排除规则的原始调度器。

常规六头测试及选择锁全部完成后，独立的扰动监督进程自动执行同一1,000原文及6,000变体，保留六个头的原阈值，生成42,000条预测，与已有A/B/C/D及原生对照联合评分，再独立核验归档。监督状态为 `perturbation/followup_state.json`，其等待阶段不提前提取测试特征，也不占用GPU。

方法依据为固定版本的[作者 hooks](https://github.com/CSSLab/SIREN/blob/88d71cbb4dd63cc61b4b6eeefefac38b6149addd/utils/model_hooks.py)、[probe](https://github.com/CSSLab/SIREN/blob/88d71cbb4dd63cc61b4b6eeefefac38b6149addd/train/probe_trainer.py)及[训练代码](https://github.com/CSSLab/SIREN/blob/88d71cbb4dd63cc61b4b6eeefefac38b6149addd/train/train_general_siren.py)。实现分别见[特征](../scripts/hanguard/siren_same_backbone_features.py)、[训练](../scripts/hanguard/siren_same_backbone_training.py)和[调度](../scripts/hanguard/siren_same_backbone_study.py)。
