# TME_Lab

从治疗前的局部组织观测，能否预测治疗早期免疫功能在什么位置发生变化？这里以三阴性乳腺癌为研究场景，分别检验组织预测、空间信息的增量和临床结局预测。

**当前进度**：已归档 BC_model 与 TME-JEPA v0.2 原型，并建立新的多方法工程结构。新主线的三阶段训练尚未接通。历史开发实验不代表临床验证。

[已有实现与运行入口](history/README.md) · [TME-JEPA 设计](methods/tme_jepa/README.md) · [方法接入](methods/README.md) · [迁移对照](docs/migration/README.md)

## 先选入口：Home 放规则，Data 放资产

**[项目分工与实际操作](docs/organization.md)** · [本机 API](docs/local-api.md) · [数据工程](data_pipeline/README.md) · [三组对照预览](experiments/README.md)

仓库只维护源代码、配置模板、协议与可公开文档。数据盘的 `data/` 保存研究登记及产品引用，`weights/` 仅用于已登记的复用参数，`runs/` 按执行留证。旧研究目录和活跃转换区保留原位，不用整盘链接作为模型输入。评价侧单独保管真值与回执。

**[下载缓冲与日志](data_pipeline/README.md#下载只需要两个位置)**：`python3 -B -m tme_lab prepare-download 20261228_batch01` 只准备本批次的目录和日志。下载、解析和入库由你自行完成。

运行 `python -B -m tme_lab layout` 可查看当前配置的目录形态与准入计数；这是只读预检，不是完整核验。新旧 ID 对照仅适用于显式选中的、已固定摘要的研究索引，不为模型授予权限。

## 代码模块拓扑

这是目标工作流。实线表示实验或数据流向，虚线表示协议、上游实现或表型函数依赖。每个方法独立提交预测，**只有评分端读取留出真值**。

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

在仓库根目录执行 `python -B -m tme_lab --help`。按[本机接口说明](docs/local-api.md)设置本机配置后，使用 `list`、`show` 查询目录；`inputs` 仅返回核准的任务视图，`submit` 将独立预测写入新的运行目录，`weight` 核对并定位权重。Python 入口为 `from tme_lab import Lab`。该接口不提供外网服务，不执行训练或计分。

## 本地检查

在仓库根目录执行。结构检查使用 Python 3.10+ 和 PyYAML 6；历史任务清单只需 Python 标准库。以下命令不需要患者数据、外部权重或 GPU。

```bash
python -B tools/check_layout.py
python -B -m unittest discover -s tests -v
python -B history/BC_model/src/bc_model/task_cli.py list
```

基线是实验角色，不是单独的算法仓库。各方法在 `methods/<名称>/src/` 维护实现，在 `scripts/` 维护命令入口。不要把 `history/`、其他方法的 `src/` 或第三方源树加入全局导入路径。

**数据边界**：原始组织、患者清单、逐例预测、权重与运行日志保留在仓外。上游软件和数据按各自条款使用；本仓库不提供临床决策服务。
