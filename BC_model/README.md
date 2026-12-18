# TNBC｜从治疗前组织预测微环境重塑

**主问题：已知治疗前浸润水平和治疗计划，空间分布还能否帮助预测未见患者治疗中的微环境？** 先验证可测性和纵向预测，再问能否改善临床响应预测。不把三项结果加成总分。

| 科学任务 | 研究地位 | 需要证明什么 |
|---|---|---|
| 微环境空间生态状态表征 | 辅助 | 在患者留出和空间负对照下，能否识别组成、功能状态与邻域组织？ |
| **治疗条件下的微环境重塑预测** | **核心** | 仅用基线和既定方案，能否预测规定窗口的实测表型，且优于不变、平均变化和静态水平参照？ |
| 重塑辅助的临床响应预测 | 下游验证 | 在相同基线信息下，重塑监督或折外预测的重塑值，能否让患者响应概率更准确？ |

**[统一评测、开发实测与复算入口](docs/BENCHMARK_RESULTS.md)**：已冻结四个公开开发子测，新增 16 行结果，复核 3 行同折参照。现行矩阵仅列 19 行开发成绩、21 行原协议数值与 22 行待测项。7 行旧试点诊断已另存，不参与现行比较。

**TONIC 分区密度仍在测量审查阶段。** 控制全组织及核心区基线 CD8 T 细胞密度与已知诱导计划，检验加入边缘区密度后预测治疗中核心区密度的误差是否下降。23 名历史开发候选中，四项分区面积均为正的交集有 17 人，不能当作通过质控人数。未拟合主模型，未读取 TONIC 响应标签。

从[现行科学任务协议](docs/TASK_PROTOCOL.md)和[研究设计草案](configs/task_protocol_draft_v2.json)开始。对照顺序、同输入要求与止步条件见[主实验和各分支基准](docs/TNBC_BENCHMARK.md)，下载状态、原始论文及公开结果复算见[基准证据与源码签收](docs/TNBC_BENCHMARK_EVIDENCE.md)。以下命令只读设计，不训练、不划分患者、不解除封存：

```bash
python -B src/bc_model/task_cli.py list
python -B src/bc_model/task_cli.py status
python -B src/bc_model/task_cli.py describe --task 治疗条件下的微环境重塑预测
python -B src/bc_model/task_cli.py validate --manifest configs/task_protocol_draft_v2.json
```

安装项目后也可用 `bc-model tasks status`；`python model.py` 无参数只列任务。仅需 Python 标准库时用上面的直达命令。`status` 读取锁定的公开汇总，不读取患者文件。`validate` 只检查临床设计，两者都不授予训练权限。

## 使用当前版本

- **导出矩阵**：`python -I -B tools/export_benchmark_matrix.py --out 新目录 --xlsx`。去掉 `--xlsx` 可仅用标准库导出 CSV；不自动执行模型。
- **核对患者输入**：[输入约定](docs/PATIENT_INPUT_V2.md)。研究模式只接受科学任务全名或语义标识。合成自检：`PYTHONPATH=src python -B tools/smoke_patient_input_v2.py --output 新目录`。
- **日常回归**：`PYTHONPATH=src CUDA_VISIBLE_DEVICES='' python -B -m pytest -q -p no:cacheprovider tests/test_research_tasks.py tests/test_current_workflow.py tests/test_patient_input_v2.py tests/test_paired_benchmark.py tests/test_benchmark_suite.py tests/test_benchmark_release.py`。需要项目测试依赖；涉及树模型和聚合核的用例还需对应隔离依赖。不要用跳过项证明组件已经通过。
- **追溯历史**：[清理范围与版本对照](docs/RESEARCH_INDEX.md) · [原型工程参考](docs/ENGINEERING_ARCHIVE.md)。归档路径保留原有字段用于复核，不映射成当前任务的完成状态。
