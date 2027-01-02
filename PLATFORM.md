# TME_Lab 工作台

**一个科研工程，按需要使用。** 查研究不必先登记模型。准备实验时，先检查仓内定义；只有确实需要输入、权重或已有提交时才选用受信配置。Benchmark 是平台内的评测规则，不是第二套 SDK。

**维护者入口**：[接管说明](AGENTS.md) → [tme-lab-platform](.agents/skills/tme-lab-platform/SKILL.md) → [工作环境](.agents/skills/tme-lab-platform/references/runtime.md)。只做普通工程维护时不走论文入库。新论文另看[九项审阅](benchmarks/INTAKE.md)。技能只在项目中维护，未发现时先读仓内正文。

## 1. 我现在能做什么？

在可信仓根运行。只需要 Python 3.10+ 与 PyYAML 6；不读取本机配置、原始数据、留出真值或运行目录。

```bash
python3 -B -m tme_lab overview
python3 -B -m tme_lab check
```

| 想确认什么 | 看哪里 | 不能据此断定什么 |
|---|---|---|
| 哪些科学问题有原生实现 | `native` 段与[任务索引](docs/native_task_map.md)，按[协议操作](docs/native_benchmarks.md) | 计分契约、研究目录、可读导出和真实验收是四种不同状态 |
| 哪些方法可接入 | `methods` 的 `status` 和 `entrypoint_declared` | 登记入口不代表依赖齐备、运行成功 |
| 是否尚无正式运行基础 | `counts.planned_methods`、`ready_with_entrypoint` 与 `approved_protocol_versions` | 前者只数计划；后两项只按登记声明统计，不能推出真实运行、验收完成或排名资格 |
| 任务还差什么 | `protocols` 的 `status`、`missing_fields` 和协议摘要 | 字段齐全不是授权；版本数不是任务完成数 |
| 谁使用哪个协议 | `experiments` 的 `protocol`、`methods`、`variants` 和 `blockers` | 阻塞清单为空也不代表有数据许可或可以训练 |
| 工程是否自洽 | `check` 的 `audit=source_only` 和 `modules_checked` | 静态导入检查不是进程隔离；不核验依赖安装、数据内容或模型性能 |

`overview` 检查元数据关联。`check` 还检查公共模块语法、指向方法/第三方/历史实现的直接静态导入和首页相对文件链接。违规返回非零；计划仍在准备中不是工程错误。`layout` 另查**配置指定**的数据目录形态。不能混用仓内定义和另一部署的许可；交接前对比 `tasks <协议ID>` 与预览的 `protocol_sha256`，不一致先停。

## 2. 不运行模型，先核对实验

```python
from tme_lab import Lab

lab = Lab()
for item in lab.overview()['experiments']:
    plan = lab.tasks.preview_experiment(item['id'], fold='02', stage='test')
    print(item['id'], plan['blockers'], plan['missing_fields'])
    print(plan['preview_sha256'], [v['variant'] for v in plan['entries']])
```

等价命令：`python3 -B -m tme_lab preview "$EXPERIMENT" --fold 02 --stage test`。`EXPERIMENT` 使用总览里的 ID，不传文件路径。Python 的 `overview`、`check`、`preview_experiment` 可显式传入 `project=`。命令行只使用当前仓根，不接收 `--config`。

预览把每个变体的允许字段分开列出。`protocol_pending` / `plan_pending` 表示等待审核；`entrypoint_missing` 表示没有声明方法入口；`method_not_ready` 表示尚未明确标记 `ready`。不要靠改状态消除阻塞。折号仅是预览参数，实际折成员必须另验。

每个 `preview_id` 保持旧语义。新的 `preview_sha256` 绑定协议原始字节摘要、所选计划、相关方法与来源记录、折和阶段；除协议外均按排序键的 JSON 内容计算。它不绑定实际代码、权重、成员或训练过程，也不替代输入或提交回执。

## 3. 提交后如何只读复核

仅用于已获准的 v1 提交。由独立保存方提供**提交时留存**的 `sha256`。不要从待验文件重算并当作预期值。没有回执时先查交接记录，不重复提交。

```bash
python3 -B -m tme_lab --config "$TASK_CFG" verify-run "$DATASET" \
  --version "$VERSION" --task "$TASK" --method "$METHOD" \
  --run-id "$RUN" --expected-sha256 "$RECEIPT_SHA256"
```

`lab.runs.verify(dataset_id, version=..., task=..., method=..., run_id=..., expected_sha256=...)` 执行同一检查。先核当前许可、版本和输入包，再按回执核对提交字节，检查字段、协议、名册顺序、折和失败行。只返回计数与回执摘要等汇总；不返回逐例内容、不读真值、不写目录。读取沿用单文档 32 MiB 上限。许可撤销或目录换版后停止，不能用它替代历史环境回放。只供目录查询的封存配置不能读取模型输入、定位权重、提交或验收运行。

`scored=false` 是正常结果。复核通过不证明实际训练使用了声明的代码，不产生模型成绩。

### 独立计分和复算

同一个 `Lab` 入口，使用单独保管的评价权限。`check-batch` 只预检整批提交，不打开答案。`score` 重新核对冻结名册、计划、输入与独立提交回执，再读取一次答案；用 `--format tsv` 输出同条件对照表。`replay` 按独立保存的报告摘要重新计算和比对。三个入口都不训练、不写运行目录，不向提交方披露真值。

首个计分器只支持完整患者级标量预测，按患者等权，另报各折均值与分母。协议、输入或分母不同必须分批；没有自动排名。见[受控评价说明](evaluation/README.md)。

## 4. 只维护一份事实

| 要改什么 | 权威来源 | 交付前核对 |
|---|---|---|
| 数据、版本与使用范围 | [数据工程](data_pipeline/README.md)及获准目录 | 来源、处理版本、许可和输入摘要分开核验 |
| 方法与上游 | [方法登记](methods/registry.yaml)、[来源登记](third_party/sources.yaml) | 来源可追溯；专属代码和环境留在方法内 |
| 评价问题和协议 | [内置 Benchmark](benchmarks/README.md) | 可见输入、目标、单位、划分、预算、失败与聚合规则独立定版 |
| 对照、变体和运行 | [实验编排](experiments/README.md) | 协议引用、方法、折、种子、配置和回执；不覆盖旧运行 |
| 统计和图表 | [分析](analysis/README.md)、[制图](visualization/README.md) | 只用获准汇总，记录分母、版本、选样与输出批次 |

新增评测按「问题 × 协议 × 数据版本」在该任务原文档内记录：数据、工程、文献分别就绪到哪里；协议是否获准；原协议复现和公平排名是否另有证据。每项附验证日期、覆盖范围、证据和下一步。没有证据写“未评估”，不以空白或零替代。文献原报、模拟、复算、方法复跑和自研实测分列。只增加方法或论文时不复制任务。

## 5. 维护交接

先运行相关测试，再运行 `python3 -B -m unittest discover -s tests -v`、`git diff --check`。未跟踪文件单独核对；交接给出原件与候选摘要、通过/失败/跳过、未测范围及可回退条件。仓库规则见[接管入口](AGENTS.md)，配置、操作示例与排错见[手册](docs/handbook.md)。
