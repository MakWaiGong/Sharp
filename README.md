# TME_Lab

**TME_Lab 是一个内置 Benchmark 的科研平台。** 数据、方法、实验与评测协议在同一工程维护，共用轻量级 SDK。只想找数据，就查目录；只想分析一份获准的矩阵，读完就可以回到自己的脚本。你不必先登记模型、搭建训练流程，或把研究数据全部改成一种格式。

**第一次接手，不用配置数据盘。** 在仓库根目录运行以下两条命令，先看有哪些协议、方法与实验，哪些仍缺条件，再检查它们的关联和代码依赖。两条命令都不启动实验。

```bash
python3 -B -m tme_lab overview
python3 -B -m tme_lab check
```

[平台分工、实验预览与回执复核](PLATFORM.md) · [协作接管](AGENTS.md) · [项目 Skill](.agents/skills/tme-lab-platform/SKILL.md) · [内置 Benchmark](benchmarks/README.md)

**从科学问题选任务**：[九项任务与 15 项仅输入资源](docs/native_task_map.md) · [原生接口与合成演练](docs/native_benchmarks.md) · [来源成绩](docs/score_evidence.md) · [基线复测计划](docs/native_baselines.md)。运行 `python3 -B -m tme_lab native-list --include-inputs` 查 36 个候选范围。可计分契约 21 个，真实数据准入 0 个；不把候选数加到既有研究目录或已验收结果中。

已有本机目录配置时，在仓根就能查有哪些研究：

```python
from tme_lab import Lab

result = Lab().data.search(scope="breast")
print(result["version"], result["count"])
```

这里数的是研究条目，不是患者。到这一步就可以停。需要更多信息时，再看[怎样按需使用 SDK](docs/handbook.md#09-检索研究并固定版本)；要扩展接口，先看[什么时候值得共用](docs/handbook.md#15-协作版本和交接模板)。

**第一次接手 → [完整使用手册](docs/handbook.md)**。在仓根先运行 `python3 -B -m tme_lab --help`。没有数据配置时，从[合成文件演练](docs/handbook.md#03-用合成文件练习一次)开始，不需要下载数据或启动训练。

| 你要做什么 | 按需选读 | 到哪里算完成 |
|---|---|---|
| 下载、整理、写自己的数据库 | [选配置](docs/handbook.md#04-找到正确的目录和配置) → [准备和续传](docs/handbook.md#05-准备下载并保留日志) → [检查](docs/handbook.md#06-下载中断和完整性检查) → [解析](docs/handbook.md#07-把原件整理成可用的数据) → [入库回读](docs/handbook.md#08-写入自己的数据库并回读) | 写入后重新查库核对，不是下载命令结束 |
| 查研究、读授权数据 | [固定目录版本](docs/handbook.md#09-检索研究并固定版本) → [读矩阵与坐标](docs/handbook.md#10-按许可读取矩阵和空间坐标) | 确认观测键、层、尺度和许可 |
| 查询任务协议 | [内置 Benchmark](benchmarks/README.md) · `python3 -B -m tme_lab tasks` | 确认评价单位、指标、协议状态和缺失项；查询不授予权限 |
| 接方法、做实验 | [预览变体](docs/handbook.md#11-接入方法并预览实验) → [任务输入与权重](docs/handbook.md#12-获取任务输入和权重) → [提交](docs/handbook.md#13-提交预测并留存回执) | 收到提交回执；未获准时停在预览 |
| 独立计分、复算 | [评价端使用说明](evaluation/README.md) · `score` / `replay` | 核对整批预测、逐折与总体分母、报告摘要；只对已获准的独立评价端开放 |
| 复核、做图、接班 | [独立评价](docs/handbook.md#14-独立评价分析和作图) → [交接单](docs/handbook.md#15-协作版本和交接模板) → [排错](docs/handbook.md#16-常见问题和命令速查) | 每张图有分母、来源和版本，下一人知道从哪里继续 |

## 研究问题与当前范围

从治疗前的局部组织观测，能否预测治疗早期免疫功能在什么位置发生变化？这里以三阴性乳腺癌为研究场景，分别检验组织预测、空间信息的增量和临床结局预测。

**当前可用**：下载位置与日志准备、研究检索、获准的小型 H5AD 读取、任务协议查询、实验预览、许可输入、权重定位和预测提交。独立评价端已支持 v1 完整标量提交的开发计分、对照表和复算，验证仅用合成数据。下载、解析和写库由使用者完成。TME-JEPA 新主线可用内置合成数据演练三阶段训练、检查点回读与续训；未开放真实训练或正式计分。原型及历史开发实验不代表临床验证。

[已有实现与运行入口](history/README.md) · [TME-JEPA 训练与设计](methods/tme_jepa/README.md) · [方法接入](methods/README.md) · [迁移对照](docs/migration/README.md)

## 先选入口：Home 放规则，Data 放资产

**[项目分工与实际操作](docs/organization.md)** · [本机 API](docs/local-api.md) · [数据工程](data_pipeline/README.md) · [三组对照预览](experiments/README.md)

仓库只维护源代码、配置模板、协议与可公开文档。数据盘的 `data/` 保存研究登记及产品引用，`weights/` 仅用于已登记的复用参数，`runs/` 按执行留证。旧研究目录和活跃转换区保留原位，不用整盘链接作为模型输入。评价侧单独保管真值与回执。

**[下载缓冲与日志](data_pipeline/README.md#下载只需要两个位置)**：`python3 -B -m tme_lab prepare-download 20261228_batch01` 只准备本批次的目录和日志。下载、解析和入库由你自行完成。

运行 `python -B -m tme_lab layout` 可查看当前配置的目录形态与准入计数；这是只读预检，不是完整核验。新旧 ID 对照仅适用于显式选中的、已固定摘要的研究索引，不为模型授予权限。

## 代码模块拓扑

下图展示完整预测实验的分工，不是每次研究都要走的流程。实线表示实验或数据流向，虚线表示协议、上游实现或表型函数依赖。每个方法独立提交预测，**只有评分端读取留出真值**。

```mermaid
---
config:
  flowchart: { rankSpacing: 36, nodeSpacing: 24, padding: 8 }
---
flowchart TD
    accTitle: TME_Lab 工程流程
    accDescr: 各方法只接收允许的输入，独立提交预测。仅评测读取留出真值，对实测与预测使用同一套表型函数。

    raw[(仓外原始数据)] --> pipeline["data_pipeline<br/>仅提供允许的输入"]
    pipeline --> plan["experiments · 实验编排"]
    protocol["benchmarks<br/>任务与评分协议"] -.-> plan

    plan --> methods["methods · 各方法独立运行"]
    methods --> jepa["自研 tme_jepa"] & stats["统计方法"] & adapter["基线适配"]
    upstream["third_party<br/>上游实现"] -.-> adapter
    jepa & stats & adapter --> runs[(仓外 runs<br/>各自提交预测)]

    truth["留出真值"] --> score["evaluation · 统一评分"]
    runs --> score
    phenotype["biology · 表型函数<br/>实测与预测共用"] -.-> score
    score --> analyze["analysis · 结果分析"] --> plot["visualization · 可视化"] --> report["docs/results · 结果文档"]
```

如果阅读器不支持 Mermaid，可[打开静态拓扑图](docs/figures/project-flow.png)。不涉及预测的测量研究可直接从标准组织观测进入 `biology → analysis`。

## 从一次空间预测实验看各模块分工

[Fig. 4 示例](experiments/paper/fig4/extra_spatial_value.yaml)比较同一个岭回归模型在加入肿瘤–免疫界面覆盖信息前后的误差。示例保留待准入状态，不会启动实验。

| 想做什么 | 去哪里 |
|---|---|
| 登记数据来源、核对平台、距离单位和患者划分 | [data_pipeline](data_pipeline/README.md) · [路径模板](configs/paths.example.yaml) |
| 接入自研模型、统计方法或第三方适配器 | [methods](methods/README.md) · [third_party](third_party/README.md) |
| 定义免疫丰度、标记阳性率、空间邻近和联合表型 | [biology](biology/README.md) |
| 规定任务、选择对照并安排同一批外折 | [benchmarks](benchmarks/README.md) · [experiments](experiments/README.md) |
| 对照实测真值评分，再检验患者级增益 | [evaluation](evaluation/README.md) · [analysis](analysis/README.md) |
| 绘图并归档可发布的汇总结果 | [visualization](visualization/README.md) · [docs/results](docs/results/README.md) |

## 本机数据接口

在仓库根目录执行 `python -B -m tme_lab --help`。按[本机接口说明](docs/local-api.md)设置本机配置后，使用 `list`、`show` 查询目录；`inputs` 仅返回核准的任务视图，`submit` 将独立预测写入新的运行目录，`weight` 核对并定位权重。Python 入口为 `from tme_lab import Lab`。平台不提供外网服务或自动训练；预测提交不触发计分。

## 本地检查

在仓库根目录执行。结构检查使用 Python 3.10+ 和 PyYAML 6；历史任务清单只需 Python 标准库。以下命令不需要患者数据、外部权重或 GPU。

```bash
python -B tools/check_layout.py
python -B -m unittest discover -s tests -v
python -B history/BC_model/src/bc_model/task_cli.py list
```

基线是实验角色，不是单独的算法仓库。各方法在 `methods/<名称>/src/` 维护实现，在 `scripts/` 维护命令入口。不要把 `history/`、其他方法的 `src/` 或第三方源树加入全局导入路径。

**数据边界**：原始组织、患者清单、逐例预测、权重与运行日志保留在仓外。上游软件和数据按各自条款使用；本仓库不提供临床决策服务。
