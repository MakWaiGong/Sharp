# 历史工程

`BC_model/` 是旧研究工程，保留其内层 `src/` 布局、测试、说明和公开汇总。新方法开发从 [methods](../methods/README.md) 开始，不将此目录加入默认包搜索路径。

| 入口 | 用途 |
|---|---|
| [旧工程说明](BC_model/README.md) | 原任务和原运行环境；其中主机路径按历史记录理解 |
| [TME-JEPA 编码](BC_model/src/bc_model/tme_jepa.py) | 表征、掩码与预测查询 |
| [组织层级](BC_model/src/bc_model/tme_hierarchy.py) | 区域汇聚、相对距离与纵向配对原型 |
| [预测读出](BC_model/src/bc_model/tme_future.py) | 密度、蛋白均值、临床读出及固定槽位集合解码 |
| [静态开发入口](BC_model/tools/tme_run.py) | 使用已核验快照的历史任务，不能从任意目录复跑 |
| [历史离线评分](BC_model/docs/OFFLINE_BENCHMARK.md) | 冻结、提交、计分和回放协议 |

只查看任务定义与历史开发准入状态，可从新仓库根运行：

```bash
python -B history/BC_model/src/bc_model/task_cli.py list
python -B history/BC_model/src/bc_model/task_cli.py status
```

旧训练脚本、临床资料与冻结评测快照各有独立前提。旧路径的兼容规则见[迁移对照表](../docs/migration/README.md)。
