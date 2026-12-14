# 训练与评估脚本

## 主实验

在仓库根目录按[复现步骤](https://github.com/HDURAIN/HanGuard/blob/paper-v1.0.1/README.md#复现步骤)准备环境、Qwen3.5-4B 和主实验数据。两项任务共用同一个训练入口。`init` 只运行一次，训练中断后在同一输出目录执行 `run` 即可。

| 入口或模块 | 用途 |
|---|---|
| [clean_ablation_study.py](clean_ablation_study.py) | 登记数据、模型、代码和环境，调度特征提取、训练和测试。用 `status` 查看进度。 |
| [clean_ablation_backbone.py](clean_ablation_backbone.py) · [clean_ablation_features.py](clean_ablation_features.py) | 加载冻结基座，保留完整输入，缓存末层词元表示及各层最后一个有效词元的表示。 |
| [clean_ablation_heads.py](clean_ablation_heads.py) | 定义分类头，包含类别查询注意力聚合、固定多层残差融合及对照结构。 |
| [clean_ablation_training.py](clean_ablation_training.py) · [clean_ablation_metrics.py](clean_ablation_metrics.py) | 训练分类头和线性探针，按验证集选模，保存恢复点并在测试集上计算指标。 |
| [remediated_dataset_contract.py](remediated_dataset_contract.py) | 核验数据发布记录、二分类标签和五分类标签的适用范围。 |
| [clean_ablation_queue.py](clean_ablation_queue.py) · [clean_ablation_runtime.py](clean_ablation_runtime.py) · [clean_ablation_io.py](clean_ablation_io.py) | 检查显卡与进程状态，配置数值计算环境，隔离原始结果和本地实验。 |

## 校验结果

```bash
# 核对七份公开归档及关联文档
python scripts/hanguard/verify_results.py

# 核对主实验归档中的注册源码
python scripts/hanguard/package_clean_ablation_results.py --verify

# 核对本次训练生成的本地归档，替换为实际的主实验输出目录
OUT=outputs/hanguard_clean_ablation_repro
python scripts/hanguard/package_clean_ablation_results.py --verify --study "$OUT"
```

主实验的本地归档位于 `outputs/archives/<实验目录名>/`。`--verify` 不训练模型，也不更新归档。`package_paper_experiment_materials.py` 用于从原始运行目录重新生成论文表格，`package_latest_experiment_results.py` 用于汇总后续研究。重新打包需要原实验环境中的文件。核对公开结果只需上面的前两条命令。

## 补充实验

以下实验独立于主实验。请先阅读[实验索引](../../docs/experiment_index.md)和[单卡显存要求](https://github.com/HDURAIN/HanGuard/blob/paper-v1.0.1/README.md#补充实验)。脚本中的默认主实验目录为 `outputs/hanguard_clean_ablation_20261022/`。若已按论文版示例训练，请将下表中的 `"$OUT"` 指向本地完成的主实验，保留缓存、检查点、预测和协议。

| 实验 | 脚本和路径参数 | 需要另行准备的材料 |
|---|---|---|
| 原生 Qwen3Guard 二分类 | [qwen3guard_clean_eval.py](qwen3guard_clean_eval.py) 的 `init --study "$OUT"` | `models/Qwen3Guard-Gen-4B/` 中的权重和分词器。空卡与共享卡调度分别见 [clean_queue](qwen3guard_clean_queue.py) 和 [shared_runner](qwen3guard_shared_runner.py)。 |
| 均值池化与共享注意力 | [paper_pooling_controls.py](paper_pooling_controls.py) 的 `init --parent "$OUT"` | 复用主实验特征缓存。 |
| MacBERT 五分类 | [paper_external_classifier.py](paper_external_classifier.py) 的 `init --parent "$OUT"` | `models/chinese-macbert-base/` 中的模型、分词器和记录修订版本及文件哈希的 `MODEL_ORIGIN.json`。 |
| 错误分析与推理效率 | [paper_error_efficiency.py](paper_error_efficiency.py) 的 `analyze --parent "$OUT"` | 完整的主实验及 Qwen3Guard 运行记录。效率测量还需两套模型的权重与空闲显卡。 |
| 补充实验调度 | [paper_followup_study.py](paper_followup_study.py) 的 `init --parent "$OUT"` | 先分别完成池化、MacBERT 和错误分析的初始化，并完成 CPU 错误分析。 |

路径参数仅指定输入位置。表中各目录需有与实验协议匹配的实际文件，公开结果目录不能直接替代本地运行目录。[字词扰动评测](../../data/safety_perturbation_test_20261104/README.md)只提供部分材料及数值结果。
