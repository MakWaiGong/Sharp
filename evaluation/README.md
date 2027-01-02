# 独立评分

先看[提交回执](../docs/handbook.md#13-提交预测并留存回执)，再看[评价、统计与绘图交接](../docs/handbook.md#14-独立评价分析和作图)。`scored=false` 表示只保存了提交，不代表得到零分。

评测端持有冻结名册和真值。每个方法只提交独立预测，附任务、版本、患者键、目标窗口、抽样号、有效性和失败原因。不同任务共享提交约定，不要求张量形状相同。

1. 对照任务核对版本、键唯一性和可评人群；不接受缺行后只给成功病例重新计算分母。
2. 对预测组织与实测组织调用[同一套读出](../biology/README.md)。真实与生成坐标未配准时不逐细胞打分。
3. 输出逐患者损失和分母。未准入、目标不可测、出分失败分报；临床人群不由 J 可评性决定。

## 当前可验证范围

`patient_mae_complete_v1` 对冻结的 v1 患者级标量预测进行**整批开发计分**，可在同一输入条件下列出多个运行。只支持已批准的 `patient_mae` 协议且 `failure_rule` 明确为 `require_complete`。不支持按成功子集打分。现有 `pending` 协议不能直接使用，也不要为测试改批准字段。历史实现见[归档说明](../history/README.md)，不要向冻结的旧实验追加提交。

只练习工程流程，在仓根执行 `python3 -B -m unittest discover -s tests -p 'test_evaluation.py' -v`。所有输入、配置、答案和提交都在独立临时目录生成；[完整示例](../tests/test_evaluation.py)包含两组预测、两个大小不同的折、乱序真值和拒收样例。

## 评价员操作

1. 在预测前冻结协议、完整名册、真实输入、目标、方法版本和比较范围。由评价方独立审核计划与真值的身份和摘要；不得从提交内容反推评价成员。计划只定义哪几次运行应当交付。
2. 每次提交后从独立留存的回执取得提交原始字节摘要。缺回执时停止；不得用待核文件自行签发预期值。没有模型端和评价端的操作系统权限隔离时，不宣称盲测。
3. 只在受控评价环境显式传入专用配置。命令写标准输出，不在磁盘自动建结果目录。若需留存，以新批次保存，核对退出码及报告摘要；不要覆盖旧文件。

```bash
python3 -B -m tme_lab --config "$EVAL_CFG" check-batch "$BATCH"
python3 -B -m tme_lab --config "$EVAL_CFG" score "$BATCH"
python3 -B -m tme_lab --config "$EVAL_CFG" score "$BATCH" --format tsv
python3 -B -m tme_lab --config "$EVAL_CFG" replay "$BATCH" --expected-sha256 "$REPORT_SHA256"
```

```python
from tme_lab import Lab
evaluator = Lab(config=dedicated_config).evaluation
preflight = evaluator.check_batch(batch_id)  # 只核提交和输入，不打开真值
report = evaluator.score(batch_id)
# retained_digest 来自先前独立保存的报告，不能现算现填。
receipt = evaluator.replay(batch_id, expected_sha256=retained_digest)
```

## 契约与信任边界

下列路径是示意，不能用作实际授权。配置只接受以下键，四个根应为互不嵌套的真实绝对目录。每次调用都重新读取。普通研究配置、仅查询配置、环境变量或默认配置均不能代替显式的评价配置。权限由管理员用独立账户、进程与挂载实施，`role` 字符串和摘要都不是身份认证。不要向方法进程提供评价配置或真值根。

```yaml
role: evaluator_v1
benchmark_root: /example/benchmarks
view_root: /example/targets
run_root: /example/runs
evaluation_root: /example/custody
evaluations:
  - {batch_id: example, sha256: "<冻结计划的 SHA-256>"}
receipts:
  - {batch_id: example, run_id: run_a, sha256: "<提交时独立保留的 SHA-256>"}
```

| 对象 | 位置和必要字段 |
|---|---|
| 计划 | `evaluation_root/<batch_id>/plan.json`：`schema=1`、`purpose`（`synthetic` 或 `development`）、`batch_id`、`dataset_id`、`version`、`task`、`split_version`、`catalog_sha256`、`protocol_sha256`、`truth_sha256`、`roster`、`runs`。名册为有序 `{patient,fold}` 列表；运行是有序 `{run_id,method,view_sha256,code_sha256,config_sha256}` 列表。 |
| 协议和公共输入 | `benchmark_root/forecasting/<task>.yaml` 和 `view_root/<dataset_id>/<version>/<task>/<method>/inputs.json`。使用[平台 v1 契约](../docs/local-api.md)，评价员按冻结计划另行获准读取这些输入；不需要训练配置。 |
| 预测 | `run_root/<run_id>/submission.json`。复用原提交校验；回执集合与计划运行集合必须相同。 |
| 真值 | `evaluation_root/<batch_id>/truth.json`：`schema=1`、`batch_id`、`protocol_sha256`、`rows`。每行仅 `{patient,fold,value}`；可乱序，但患者唯一、折一致、成员恰好覆盖全名册。 |

各 SHA-256 使用 64 位小写十六进制。文件固定原始字节，单件不超过 32 MiB。配置、计划、真值、输入、预测、逐例损失均不入 Git。目录版本及代码、配置摘要按独立计划核对，不重读整个数据库，也不证明实际训练过程。撤销评价授权须更新保管端配置和对应挂载；训练配置变化不会自动更新独立评价快照。

## 计分顺序和结果解读

- `check-batch` 只核对计划、公共视图、整批回执和预测。即使真值文件缺失，预检也可以成功；`truth_opened=false` 与 `scored=false` 不是成绩。`score` 和 `replay` 不沿用预检缓存，每次从头重验。
- **先查整批，后读答案。** 逐个核对冻结视图、患者顺序、折、协议、代码配置及提交摘要。不同方法的视图文件可因方法 ID 不同而有不同摘要，但有序输入行按规范 JSON 比较必须完全相同，包括缺失值。不同信息预算、消融和不同成员另建批次。只要一个运行错折、缺行、重复、失败、数值非法或不匹配，即拒收整批，不打开真值。
- 通过后一次读取冻结答案，按键对齐。总体 MAE 是所有患者绝对误差的算术平均，**不是折均值的等权平均**。每折单列 `n` 和 `mae`；核对 `n_scored = n_patients × n_runs`。按计划顺序展示，不选最佳运行或宣称显著性。
- JSON 的 `report_sha256` 是去掉该字段后按排序键、紧凑 JSON 编码的摘要，不是终端文本或 TSV 的文件摘要。TSV 每个运行有一行 `overall` 和每折一行 `fold`，二者不能重复计数。输出不含逐例键、预测或答案；小样本折汇总仍须审查披露风险，仅限获准用途。
- `replay` 重新验证并调用同一评分器，与独立保存的报告摘要比较。它不等于独立算法复现。未通过返回非零，不输出局部成绩。无论何种用途，当前均为 `rankable=false`；模拟结果不得填入模型成绩表。
