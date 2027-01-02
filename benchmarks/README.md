# TME_Lab 内置 Benchmark

从[平台首页](../README.md)进入。同一套 `Lab` 接口查研究、查任务、预览实验和提交预测。`benchmarks/` 维护评测规则，[实验层](../experiments/README.md)选择方法和对照，[评价层](../evaluation/README.md)负责独立计分。无需第二套工程、命令行或数据目录。

## 从任务与数据范围查找原生协议

[任务索引](../docs/native_task_map.md)按科学问题组织 9 份档案，包含 20 个完整默认协议范围和 1 个受限 WMC 范围；另 15 项不允许评分。[范围登记](native/registry.json)是这些候选项的唯一准入状态来源，指向原生 YAML 和相应实现。来源状态及文献分数不是许可。工作台的 `native` 单独汇总它们；现版治理脚本只统计 forecasting 正式行，不把本候选表当成已准入。正式启用前须另审文档、治理登记、数据版本和权限。

```bash
python3 -B -m tme_lab native-list --include-inputs
python3 -B -m tme_lab native-describe frozen_embedding_wmc
python3 -B -m tme_lab reported --kind paper_current --entry-id spatial_domain_dlpfc
```

[统一接口与托管规范](../docs/native_benchmarks.md) · [分源记录](../docs/score_evidence.md) · [复测计划](../docs/native_baselines.md)

## 查询预测任务（原 v1）

在仓根使用已配置 `benchmark_root` 的本机配置。这里只读协议，不需要数据盘、权重或运行目录。

```bash
python3 -B -m tme_lab tasks
python3 -B -m tme_lab tasks early_localization_v1
```

```python
from tme_lab import Lab
lab = Lab()
index = lab.tasks.list()
for row in index["tasks"]:
    print(row["id"], row["status"], row["missing_fields"])
card = lab.tasks.describe("early_localization_v1")
print(card["unit"], card["metric"], card["protocol_sha256"])
```

`count` 统计协议版本，不是已完成的 Benchmark 数量。协议原始字节的 `protocol_sha256` 与[许可输入包](../docs/local-api.md)使用同一计算方式。`missing_fields` 只报告 v1 所需字段缺项；空列表不表示有真实数据、方法、训练授权或评分结果。`pending` 只能查阅和预览；`approved` 也须另验研究、方法视图许可和输入包摘要。

## 如何维护

先看[项目 Skill](../.agents/skills/tme-lab-platform/SKILL.md)和[入库审阅规范](INTAKE.md)。`python3 -B .agents/skills/tme-lab-platform/scripts/check_layout.py --print-status` 只读生成当前验收视图。没有已准入协议时返回空的正式行，仍列待准入项；空表不代表建设失败。候选、临时副本和历史实现不计入正式完成数。

获准协议以 `task_key` 关联 `benchmarks/tasks/<task_key>/README.md`（未指定时使用协议 `id`）。相同问题按版本共用主文档；在[13 节模板](../.agents/skills/tme-lab-platform/templates/task.md)第 12 节按 `id` × `cohort_version` 各写一行，用相对链接指向仓内非空、可公开的证据。数据、工程、文献选 `就绪`、`部分`、`未就绪`、`待核`；复现与排名还可选 `未评估`、`不适用`。前三项同一行均就绪才计入该范围的建设完成数，资格另报。当前开发计分不能作为排名已就绪的证据。日期及第 13 节首条同步。既有协议原文与摘要不得为通过检查而改写。

`forecasting/<id>.yaml` 是对应协议的唯一来源，文件名和 `id` 必须一致。实验通过 `benchmark` 引用这个 ID，不复制协议或另填状态表。`python3 -B tools/check_layout.py` 离线检查仓内预测协议和 `experiments/paper/` 下的实验计划，包括方法引用、重复实验 ID 和待准入协议误用。它不检查数据内容或运行结果。

协议版本规定输入权限、评价对象、真实目标、准入、划分、训练预算、评分和失败处理。只要改变信息预算或主终点就需要新版本，不能在实验配置里覆盖。

[早期功能定位示例](forecasting/early_localization_v1.yaml)处于 `pending`。尚缺数据许可、患者划分、阈值和失败处理，不能执行。现存旧版工具的使用范围见[历史独立评测说明](../history/BC_model/docs/OFFLINE_BENCHMARK.md)。
