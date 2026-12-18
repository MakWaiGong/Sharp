# TNBC｜从治疗前组织预测微环境重塑

**主问题：已知治疗前浸润水平和治疗计划，空间分布还能否帮助预测未见患者治疗中的微环境？** 先验证可测性和纵向预测，再问能否改善临床响应预测。不把三项结果加成总分。

**[科学问题、领域痛点与课题定位](docs/RESEARCH_FRAMING.md)**：以治疗前预测空间重塑为核心，空间状态表征为辅助，疗效预测为下游验证。

**[后续基线和自研模型共用的独立评测入口](docs/OFFLINE_BENCHMARK.md)**：`python -I -B benchmark.py --help`。模型只负责产生折外预测和训练记录，评价侧统一执行 `freeze → submit → score`；训练日志、旧 `evaluate` 工程自检和矩阵导出均不能替代此入口。无需 PyTorch 或模型权重。

| 科学任务 | 研究地位 | 需要证明什么 |
|---|---|---|
| 微环境空间生态状态表征 | 辅助 | 在患者留出和空间负对照下，能否识别组成、功能状态与邻域组织？ |
| **治疗条件下的微环境重塑预测** | **核心** | 仅用基线和既定方案，能否预测规定窗口的实测表型，且优于不变、平均变化和静态水平参照？ |
| 重塑辅助的临床响应预测 | 下游验证 | 在相同基线信息下，重塑监督或折外预测的重塑值，能否让患者响应概率更准确？ |

**[统一评测 v3、成绩与补测清单](docs/BENCHMARK_V3.md)**：25 行开发成绩（含 6 个新增 Stanford 对照）、30 行论文原文或摘要、27 行作者单表、111 行作者表复算、22 项未测。Stanford 注释复现中，无图词典的患者等权宏 F1 为 0.7159，真实邻域词典为 0.7020；未证明空间增益。[前版复核记录](docs/BENCHMARK_RESULTS.md)保留，7 行历史试点不参与比较。

**TONIC 正式分区密度未放行。** 后续 v4/v5 无治疗臂开发试点已冻结 12 人 20 项对照，lqh 上使用 `benchmark.py replay-tonic --out 新报告.json` 原地复算，严禁追加新提交。v3 的 17 人只是正面积交集。正式主设计还需治疗计划、可比时窗/标本和可靠测量；不能借技术试点自动放行。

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
