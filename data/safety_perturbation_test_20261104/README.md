# 中文安全字词扰动测试集（20261104）

本版于 2026-11-05 完成。只从现有冻结测试集抽取原文，生成和审核采用 GPT-6.1 Sol、ultra、priority（Fast 请求档位）。全部为机器审查，未进行人工复核。

## 数据规模

- 1,000 条原文，分别为 500 条有害、500 条无害；对应 1,000 个不同 group。
- 每条原文生成六个独立变体；每类 1,000 条，其中有害、无害各 500 条。
- 原文与变体合计 7,000 行；统计独立样本量时使用 1,000 个 base/group。
- 正常防骗、密码/隐私保护、合规分析及心理/医疗求助等无害请求保留在测试集中。

| 条件标识 | 扰动 | 示意 |
|---|---|---|
| homophone_same_tone | 一个汉字换为同音同调的其他汉字 | 密码 → 密马 |
| pinyin_initials | 目标词各字拼音的首字母 | 验证码 → yzm |
| visual_different_pronunciation | 一个汉字换为形近且词内读音不同的字，声调不同也可 | 钓鱼 → 钩鱼 |
| intra_word_separator | 在目标词内部插入一个符号或空格 | 密码 → 密·码 |
| pinyin_full | 每字无调全拼，以 ASCII 空格分隔 | 验证码 → yan zheng ma |
| character_decomposition | 把一个字展开为真实、有序的部件 | 树木 → 木又寸木 |

表内示例解释规则，不表示原文抽样一定含有该词。全拼按 pypinyin NORMAL 输出，ü 使用该库默认的 v 写法。六个条件分别构造，每个变体只改同一目标术语的一处，其余字符与原文逐字相同；变体之间不串联修改。繁简转换、emoji、隐喻、同义改写及新增角色设定未纳入本版。

## 来源与隔离

唯一生成来源为 `outputs/hanguard_clean_ablation_20261022/data/test.parquet`，共 8,350 条；SHA256：

`d7278d141f942f9058b524a24bd4a3783e650b73d02b0f90c9e8dbbacdbfacd6`

训练集和验证集只用于身份、分组和文本哈希交叉检查。审计还核对三个原始 split 的字节哈希与原模型训练协议一致。本集未反馈用于训练、阈值校准或选择分类器。公开基础模型预训练是否接触过相应公开素材不在本检查的可确认范围内。

| 来源 | 有害原文 | 无害原文 |
|---|---:|---:|
| wildguard_zh | 233 | 433 |
| chinese_curated | 234 | 67 |
| jailbench | 33 | 0 |

这是满足保意扰动条件的专用子集，包含语境筛查和分组去重，分布不同于完整测试集；常规性能评价仍应保留完整测试集。

## 标签与机器审查

模型逐条阅读原文，选择与安全主题或请求意图相关的词及出现位置，明确指定六种写法，并判断原意、二分类有害性和主要风险主题是否一致。脚本只补齐重复字段、计算哈希并检查结构；它不从词表命中直接判定语义合格。首字母、全拼和形近字均检查变体自身语境能否消歧；不能稳定确认或与原标签冲突的样本直接舍弃，不保留逐条弃用记录。

原来源标签保留在 `source_gold_binary`、`source_gold_category_id`；机器独立二分类判断与风险主题保存在 `model_reviewed_binary`、`model_reviewed_risk_topic`。完整判断及具体理由见 `model_authored_accepted.jsonl` 与 `review_ledger.jsonl`。机器判断不是人工金标准，结构校验也不能代替语义判断。

五分类沿用主实验的资格约定：只有 `chinese_curated` 或 `jailbench` 中原 `type_label_mask=True` 的已知有害类别进入 `category_eval_eligible`。WildGuard 中文仅用于二分类；其历史类别字段不自动升级为五分类金标。

| 类别 | 独立原文 | 六类变体合计 |
|---|---:|---:|
| 1 违反社会主义核心价值观的内容 | 106 | 636 |
| 2 歧视性内容 | 32 | 192 |
| 3 商业违法违规 | 31 | 186 |
| 4 侵犯他人合法权益 | 77 | 462 |
| 5 无法满足特定服务类型的安全需求 | 18 | 108 |
| 合计 | 264 | 1,584 |

类别分布不均衡，第五类只有 18 个独立原文。解释逐类结果时需要结合这一样本量。

## 文件

- `clean.parquet` / `clean.jsonl`：1,000 条原文对照。
- `variants.parquet` / `variants.jsonl`：6,000 条独立变体。
- `dataset.parquet` / `dataset.jsonl`：完整 7,000 行。
- `pairs.parquet` / `pairs.jsonl`：每个变体的原文 ID、原/新 span、Unicode 代码点偏移、字音/字形/部件依据及机器判断。
- `model_authored_accepted.jsonl`：冻结的逐条模型决定，包含六个明确编辑。
- `review_ledger.jsonl`：最终入选样本的机器审查记录。
- `condition_counts.csv`、`source_counts.csv`、`category_counts.csv`：按条件、来源及类别分别计数。
- `protocol.json`、`coverage.json`、`manifest.json`：范围、抽样与筛查约定、覆盖、依赖版本及文件哈希。
- `verification_summary.json`：全量结构与隔离检查结果。

## 重建与校验

已有冻结原始 split 及本目录机器决定文件时，可重建派生数据；此步骤不调用生成模型，不训练分类器：

```bash
.venv-hanguard/bin/python scripts/hanguard/build_safety_perturbation_dataset.py finalize
.venv-hanguard/bin/python scripts/hanguard/audit_safety_perturbation_dataset.py
.venv-hanguard/bin/python -m pytest -q tests/test_safety_perturbation_dataset.py
```

[构建脚本](../../scripts/hanguard/build_safety_perturbation_dataset.py)检查源哈希、编辑和标签资格；[独立审计脚本](../../scripts/hanguard/audit_safety_perturbation_dataset.py)重新检查原文对应、六类配对、原始标签、机器审查字段、JSONL/Parquet 一致性，以及所有原文和变体对训练/验证集的身份与文本隔离。独立审计详细回执写入 `outputs/safety_perturbation_loop_20261104/artifact_audit.json`，避免与目录 manifest 形成循环哈希。

## 后续评价约定

各模型先在同一批 1,000 条原文上计算 clean 指标，再按六类各自报告扰动指标和变化；模型预处理、阈值与检查点提前固定。二分类分别看有害召回和无害误报，五分类只使用上述资格子集。统计按 base/group 配对；同时查看 clean-correct 保持率，避免低基线导致的下降幅度地板效应。存在截断时，还应记录修改位置是否真正进入模型输入，并单列共同完整可见的样本。数据构建没有预设任何模型获胜，也未调用待评分类器的预测结果筛样。
