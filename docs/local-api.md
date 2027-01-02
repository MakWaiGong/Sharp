# TME_Lab 本机接口 v1

多单元与矩阵任务复用 `Lab`，另见[原生任务接口、授权和提交格式](native_benchmarks.md)。下列 v1 配置、标量行和评价回执不适用于这些任务；两个版本不能相互代用。

本页是原五个入口的字段参考。只查目录看第 1 节；读获准矩阵看[研究读取](handbook.md#10-按许可读取矩阵和空间坐标)。第 3、4 节的固定字段只约束对应的 v1 任务和提交，不是所有研究都要采用的数据结构。任务查询见[内置 Benchmark](../benchmarks/README.md)，全部入口见[命令速查](handbook.md#16-常见问题和命令速查)。

**按需扩展，保留旧用法。** 例如，`lab.list()` 和 `lab.show()` 保留原字段；要按平台筛选或用已登记的别名时，改用 `lab.data.search()` 和 `lab.data.describe()`，不必改写原有脚本。扩展查询不增加数据权限。参见[目录查询示例](handbook.md#09-检索研究并固定版本)与[接口演进原则](handbook.md#15-协作版本和交接模板)。

面向同一台机器上的研究人员、调度程序和外部方法。**按研究标识、目录版本、任务和方法选择输入**，不要从旧文件夹名推断队列。此接口不启动 HTTP 服务，不估计模型，不负责审批。评价端另用[独立配置](../evaluation/README.md)，不向方法开放。

## 1. 在代码仓根目录查询

依赖 Python 3.10+ 和 PyYAML 6。直接使用 `python3 -B -m tme_lab`，无需安装方法环境。安装本项目后也可使用 `tme-lab`。命令成功时标准输出为 JSON；参数或校验失败返回非零状态，不要把错误结果当成空数据。

```bash
python3 -B -m tme_lab list --scope breast
python3 -B -m tme_lab list --search Xenium
VERSION=$(python3 -B -m tme_lab list | python3 -c 'import json,sys; print(json.load(sys.stdin)["version"])')
python3 -B -m tme_lab show breast_atlas_wu --version "$VERSION"
```

```python
from tme_lab import Lab

lab = Lab()  # 也可以用 Lab(config="/absolute/path/to/paths.local.yaml")
batch = lab.list(scope="breast")
study = lab.show("breast_atlas_wu", version=batch["version"])
print(study["title"], study["training_approved"])
```

`list` 按主分类和可见字段查找；空格分隔的检索词要全部命中。`show` 只返回研究级字段，不列患者、原文件位置或评分真值。`version` 是目录快照标识，不是模型、实验或论文的版本。实验开始前固定版本，不要在每次提交前自动改取最新值。

## 2. 运维配置与授权边界

由数据管理员准备独立可信的配置。优先级：显式 `--config`（写在子命令前）或 `Lab(config=...)` → `TME_LAB_CONFIG` 环境变量 → 当前工作目录的 `configs/paths.local.yaml`。参见[配置模板](../configs/paths.example.yaml)。不要将机器路径、许可清单或真实提交物纳入 Git。

- `data_root` 指向数据盘的 `data/`，而非上一级；`run_root`、`weights_root` 分别指向同级 `runs/`、`weights/`，`benchmark_root` 指向代码仓的 `benchmarks/`。使用真实绝对目录，不允许用软链接选择根。`upstream_root` 留给方法适配器，不由此接口加载。
- `catalog_sha256` 来自受信发布记录。`manifests/catalog.json` 的 `schema=1`、`version`、`snapshot_at`、`files` 绑定快照。`version` 为 `v1-` 加三张表的文件名到 SHA-256 映射（键排序、无多余空格的 JSON）之 SHA-256 前 16 位。查询只读取已核对的研究表，不扫描患者文件。全面检查在数据盘根目录另行执行 `python3 -I -B data/manifests/audit.py`。
- `views` 和 `weights` 默认为空；缺少授权时拒绝访问，不猜测路径。**当前真实目录全部为 `training_approved=no`**，`early_localization_v1` 仍为 `pending`，因此查目录可以，读真实输入、训练、提交真实预测不可以。不得靠改名或改状态绕过审核。
- 本机配置由可信操作员控制，不是 OS 权限边界。外部方法若不受信任，只向它传递已过滤的输入副本，不共享配置、整块数据盘或评分环境权限。患者键与预测结果同样受控。

## 3. 已获准的独立输入包

v1 只支持**患者级、基线到治疗早期、单标量 MAE 预测**。未接入张量任务、跨任务自动特征选择、训练标签或在线评分。方法适配器不需要共用解释器。

```bash
python3 -B -m tme_lab inputs "$DATASET" --version "$VERSION" --task "$TASK" --method "$METHOD"
python3 -B -m tme_lab submit "$DATASET" --version "$VERSION" --task "$TASK" --method "$METHOD" \
  --run-id "$RUN" --predictions "$PREDICTIONS"
python3 -B -m tme_lab weight "$WEIGHT" --version "$WEIGHT_VERSION"
```

对应 Python 调用：`lab.inputs(dataset_id, version=..., task=..., method=...)`、`lab.submit(dataset_id, version=..., task=..., method=..., run_id=..., predictions=...)`、`lab.weight(weight_id, version=...)`。`predictions` 接受 Python 字典或 JSON 文件路径。所有 ID 都是单段标识，不是文件路径。

输入必须同时满足以下约束：

1. 新目录版本中该研究为 `verified`、`training_approved=yes` 且非 `restricted`。即使下载校验通过，也不自动放行。当前封存快照不能原地改成已授权版本。
2. `views` 有唯一匹配项 `{dataset_id, version, task, method, sha256}`。摘要是预先独立留存的**输入包原始字节**摘要。每份视图只为该方法、该任务准备。
3. `benchmark_root/forecasting/<task>.yaml` 明确 `approved`，协议 ID、研究版本、划分版本、任务、阶段、预算、失败规则、表型规则和 `allowed_features` 齐全。协议原文摘要写入输入包。协议声明和许可由管理员审查，不由接口自动批准。
4. `data_root/targets/<dataset_id>/<version>/<task>/<method>/inputs.json` 为单独常规文件。顶层**仅有** `schema`（整数 1）、`dataset_id`、`version`、`task`、`method`、`split_version`、`protocol_sha256`、`rows`。每行只有 `patient`、`fold` 和 `features`。使用去标识键；患者唯一，特征键与白名单完全一致，值为有限数值或 `null`，不把缺失填为零。白名单不得含目标或真值字段。视图在发布前完成角色过滤和泄漏检查，接口不能判断某个看似合法的特征是否暗含结果。每个 JSON 文件上限 32 MiB。

## 4. 预测、失败与回执

预测文件的例子（仅演示结构；三个占位摘要需替换为实际的 64 位小写十六进制 SHA-256）：

```json
{
  "view_sha256": "<来自已核对输入的 view_sha256>",
  "code_sha256": "<代码归档摘要>",
  "config_sha256": "<运行配置摘要>",
  "rows": [
    {"patient": "p1", "fold": "a", "value": 0, "reason": null},
    {"patient": "p2", "fold": "b", "value": null, "reason": "missing_measurement"}
  ]
}
```

必须恰好覆盖许可输入中的每位患者，保留同一外折。拒绝错折、重复、漏报、额外列、无穷值及自报真值。一次新提交只创建 `runs/<run_id>/submission.json`，已占用 ID 拒绝覆盖。写入前失败不占 ID；中途 I/O 异常则保留该 ID 供人工排查。返回行数、失败数、提交摘要和 `scored=false`，回执应独立留存。代码、配置摘要是提交者的声明，不证明实际训练过程。

只有独立评分端持有冻结真值和完整名册。`submit` 与 `verify-run` 均不自动计分。评价端在[当前计分器](../evaluation/README.md)中核对独立回执和整批预测；不能直接把新格式传给旧评测器。旧协议说明见[归档文档](../history/BC_model/docs/OFFLINE_BENCHMARK.md)。

权重登记项为 `{weight_id, version, sha256}`，与目录版本无关。只允许 `weights_root/<weight_id>/<version>/weights.safetensors`，逐字节核验后返回位置，不反序列化、不下载、不调 GPU。完整合成例子见[接口测试](../tests/test_local_api.py)：`python3 -B -m unittest discover -s tests -p 'test_local_api.py' -v`。
