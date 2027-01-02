# TME_Lab 原生 Benchmark：从查协议到独立回放

[平台工作台](../PLATFORM.md) · [按科学问题选任务](native_task_map.md) · [来源成绩](score_evidence.md) · [基线复测计划](native_baselines.md)

**当前允许的默认用法是只读查询与合成演练。** 36 个候选入口均为 `pending`；9 个任务覆盖 21 个有评价契约的范围，另 15 个只有数据读取能力。定义、运行权限、真实复现、可排名性是四件事。没有已批准的开发数据版本；本接口不批准方法、不训练、不提供临床决策。运行时不需要旧工程、旧 Python 包、上游实现或联网。以下均从可信的完整仓根运行；仅安装 Python 模块不会附带仓内协议与资料表。

## 1. 先试这几条命令

```bash
python3 -B -m tme_lab check
python3 -B -m tme_lab native-list --include-inputs
python3 -B -m tme_lab native-list --task-key treatment_response_prediction
python3 -B -m tme_lab native-describe spatial_domain_dlpfc
python3 -B -m tme_lab reported --entry-id spatial_domain_dlpfc --kind paper_current
python3 -B -m unittest discover -s tests -p test_native_end_to_end.py -v
```

前五条只依赖 Python 3.10+、PyYAML 6。最后一条用临时目录演练，数值测试需要[可选科学依赖](../pyproject.toml)，跳过不能算通过。缺依赖时请先核对批准的环境。完整平台回归：`python3 -B -m unittest discover -s tests -v`，不在历史研究目录执行。`overview` 的 `native` 是候选摘要；原 `counts.protocol_versions` 和 `tasks` 仍仅指 forecasting v1，`lab.data.search` 仍查外部研究目录，不能把三者的数量相加。

```python
from tme_lab import Lab
lab = Lab()
print(lab.tasks.list_native()['inventory'])
print(lab.tasks.open('spatial_domain_osmfish').describe()['dataset_id'])  # osmfish_mouse_cortex
print(lab.tasks.open('rna_to_adt_citeseq').describe()['task_key'])  # rna_to_protein_prediction
print(lab.tasks.open('frozen_embedding_wmc').describe()['scope'])  # wmc_only
print(lab.results.reported(kind='paper')['count'])   # 482 个来源行，不是 482 篇论文
```

`open` 可用入口 ID、协议 ID、数据集 ID，或唯一的任务键。多队列任务需附 `dataset_id=`。三个元数据入口可指定 `project=`；命令行只用当前仓。`describe()` 不会发放读取权限。[登记](../benchmarks/native/registry.json)固定来源提交、发布清单摘要、数据集、范围及原协议/本地协议两套 SHA-256；`source-snapshot/` 是历史定位记号，不是文件根。未改科学字段的本地化处理不表示认证旧版状态。没有把旧方法或数据路径加入 SDK。

### 从旧版本迁移

`entry_id` 现在使用有含义的英文名，见[任务及输入资源](native_task_map.md)。例如 `spatial_domain_osmfish` 指定小鼠体感皮层空间域识别，`input_tonic_imaging` 只供读取。数字序号不再是可调用的入口或别名。调用方可凭原 `dataset_id` 和 `protocol_id` 核对新名称，不能按表格行号对应。来源研究登记号、协议版本、文献原始行定位与划分未改。

旧登记摘要、输入清单、计划、提交与回执必须与原代码版本一起保存。新视图须由保管方按新登记重新核准和签发，包括以 `entry_id` 命名的监督子目录；不要直接改旧文件或把新摘要填入旧许可。`reported --entry-id` 使用新名称查询同一来源关联，历史 `source_rows` 等定位字段按来源原样保留。

## 2. 查清要交什么

| 契约与逐字段示例 | 入口 | 提交范围与限制 |
|---|---|---|
| [空间域](contract_spatial.md) | Visium DLPFC、osmFISH、STARmap | `all`。DLPFC 按片读取，12 片全交，给定簇数；其余两个标本不提供簇数。 |
| [注释](contract_annotation.md) | Baron、Xin、Segerstolpe | `test`。Baron 按折 1–4 独立读取，单折结果不是完整基准；其余为固定折。 |
| [表征和丰度](contract_representation.md) | 肺组织整合、CITE-seq、WMC | 整合和冻结表征用 `all`，冻结评价限 WMC。CITE-seq 按 `test` 交指定折，RNA 轴不等于 ADT 轴，无验证集。 |
| [非配对分布](contract_perturb.md) | Kang、GBM、sci-Plex | `test` 仅源群体。按条件独立评价，sci-Plex 仅含 sci-Plex3 的九项，不包括 4i。 |
| [临床](contract_clinical.md) | DRFS、PFS、治疗响应 | `test`。DRFS 与 PFS 分开；黑色素瘤 PRE 外测按来源样本到患者映射；DeepPT 是预测表达到响应，8 个单元不混池。 |

[仅输入资源清单](native_task_map.md#15-个仅输入资源)不提供计分。多平台单细胞输入只有 RNA，没有配对真值；统一使用 `load('all')`，内部按无分区资源读取。TONIC、NSCLC 空间段输入的原始 `split` 为 `None`。`all` 只表示获准的全部输入，不能替代有 `test` 的任务提交阶段。

## 3. 输入由管理方另发，不把原件目录交给方法

先在独立保管环境确认数据许可、去标识、病例映射、训练重叠、折成员、标签可见性、文件格式与数值轴，形成最小不可变导出。使用按账号、折、阶段隔离的只读挂载和独立缓存，模型进程只取得必要的输入，不能持有管理员配置、清单目录、评价对象、真实路径或真值。`Lab` 是受信宿主库，不是同一进程中的权限沙箱；哈希不能证明授权或无泄漏，特别是未申明的容器内部信息和多折交叉污染。重新授权、撤销后要结束旧进程并清空其访问能力，已返回对象不会自动失效。对临床、标签混装和来源未明材料，不得以原件改名代替保管方投影。

两种配置都是受信 YAML（也可为 JSON），互斥、显式传给 `Lab(config)` 或 `--config`，不取环境变量。根目录须为互不相含、实际存在的绝对目录，文件无符号或硬链接；`benchmark_root` 指向本地仓内 `benchmarks`。**不要把下面的字段说明当成授权配置。**

| 配置 | 必填字段 |
|---|---|
| 共同 | `role, purpose, benchmark_root, registry_sha256, view_root, run_root`。登记摘要由独立签收方留存。 |
| 操作端 | `role=native_operator_v1`，另含 `views` 数组，每项仅 `view_id, method, sha256`；最后一项为视图清单原字节摘要。 |
| 评价端 | `role=native_evaluator_v1`，另含 `evaluation_root, evaluations, receipts`。`evaluations` 每项仅 `batch_id, sha256`（计划原字节摘要）；`receipts` 每项仅 `batch_id, run_id, sha256`（独立留存的提交摘要）。 |

`purpose=synthetic` 仅用隔离构造的假数据且 `data_version` 必须以 `synthetic-` 开头。`development` 还需要独立审阅后登记为 `approved`、实际版本与登记一致、文件非空、授权与冻结名册一致。候选版不提供修改授权的命令。不得给真实数据换合成标记。真实环境需在准入前另验治理状态、权限部署、成员证据、资源预算与发布文件；没有生产或正式排名模式。

`view_root/<view_id>/view.json` 使用 UTF-8 JSON，严格字段：

```text
schema=1, view_id, entry_id, protocol_sha256, purpose, data_version,
split_version, fold, stages, files, roster
```

- `fold` 按清单使用原类型和值（含 `null`）；调用时也须传同值。结果另记 `effective_fold`，例如 CITE-seq 默认 0。`stages` 是 `train/validation/test/all` 中实际许可的非空子集，`val` 调用别名映射到 `validation`。`get_split` 省略未授权的阶段成员和 ignored 成员；`list_units` 是协议/产品目录，不推导文件可用性或批准。
- `files` 是相对于同级 `payload/` 的 POSIX 路径到原字节 SHA-256 的完整映射；产品目录、名称和阶段约束见上表。先限制声明，再核全目录和文件摘要，包括**已获准**的训练/验证产品；不需要监督时必须单独导出无监督根。只做合成计分单测可用空映射，不等于读取测试已通过。评价前重新核对非空导出和输入轴，不表示每个数值已解码。单独提供无真值的索引、表达、特征和坐标，不将猜测的名单写回。
- `roster={"units":{...}}` 是保管方独立冻结的期望名册，不是从提交生成。每单元 `sample_ids` 唯一且有序；其他键依上表。分布任务的目标群体身份仅交受信宿主，不返回方法。Baron 的全折清单仅用于汇总，`fold=null, stages=["test"]`，`payload/fold_1/` 至 `fold_4/` 各存该折独立的测试投影，绝不放训练监督。全折清单不允许模型读取，真实汇总前另核四折来源回执和隔离证明。
- 非合成 WMC 须在清单旁独立提供 `wmc_ids.txt`，按原公开单元和细胞顺序核验 149 单元、57,216 个命名空间内 ID；CITE-seq 另核 `SLN111_ids.txt`（20,177）和 `SLN208_ids.txt`（19,698）与两折训练/留出双向顺序。以固定的原字节 SHA-256 为准，不能用自制排序表替换。仅有该摘要不能证明已核验名单实体。

## 4. 封存预测，先验整批再开真值

受信宿主使用示例（变量必须由经核准的调度方提供，非一键执行命令）：

```python
op = Lab(operator_config)
task = op.tasks.open(entry_id, view_id=view_id, method=method)
print(task.list_units(fold=fold))
parts = task.get_split(fold=fold)
view = task.load(stage, fold=fold, unit_id=unit_id, load_expression=True)
# 在隔离方法进程产生预测。这里只接收已生成并按 ID 标注的普通 JSON。
receipt = op.runs.submit_native(view_id, method=method, run_id=run_id, predictions=prediction_path)
verified = op.runs.verify_native(view_id, method=method, run_id=run_id, expected_sha256=retained_receipt)
```

预测文件严格含 `view_sha256, code_sha256, config_sha256, units`。每个 `units[unit_id]` 按契约提供带键数组。校验完整后原子预留 `run_id`，写入 `run_root/<run_id>/submission.json`（schema 2），不覆写，不自动计分。丢回执先查账，失败留下预留 ID。文件摘要都是小写十六进制 SHA-256。单份原生提交含外层声明上限 512 MiB，视图及真值 JSON 同限；与各家族的数值内存上限不同，尤其大嵌入可能超过传输限制。预留解析、矩阵和整批常驻内存；超限停下另审传输方案，不静默抽样。v1 格式保持不变。

评价端独占 `evaluation_root/<batch_id>/`。`plan.json` 含 `schema=1, purpose, batch_id, entry_id, protocol_sha256, view_id, view_sha256, truth_sha256, runs`。`runs` 各项仅 `method, run_id, code_sha256, config_sha256`，一个批次一个视图，运行列表与回执集合完全相同。`truth.json` 仅 `schema=1, batch_id, view_sha256, units`。真值按独立固定的成员、特征和终点来源制作，禁止方法接触。

```python
custody = Lab(evaluator_config).evaluation
checked = custody.check_native_batch(batch_id)  # 到这一步不打开留出真值
# 以下两项均需另获评价授权，且都会打开真值。
report = custody.score_native(batch_id)
confirmed = custody.replay_native(batch_id, expected_sha256=retained_report_hash)
rows = Lab().results.compare(report, expected_sha256=retained_report_hash)
```

先检查整批的授权、计划、导出、回执、预测范围和字段，再用已验证提交读取一次真值。报告含 `metrics, counts, details, complete` 和条件、摘要，不列逐例预测。保管方按披露规则保存汇总；小样本分组也不自动公开。`report_sha256` 对移除此字段后的 UTF-8 JSON（键排序、紧凑分隔、无 ASCII 转义、禁止非有限值）计算，不是打印文本的文件哈希；独立留存，勿用待验对象自产摘要代替。`compare` 和 TSV 仅用于同批完整的有限指标；不同协议不能拼总榜。未定义、单折未完整时查看 JSON 的分母和原因。`rankable=false` 始终有效。

```bash
python3 -B -m tme_lab --config "$OP" native-submit "$VIEW" --method "$METHOD" --run-id "$RUN" --predictions "$PRED"
python3 -B -m tme_lab --config "$OP" native-verify-run "$VIEW" --method "$METHOD" --run-id "$RUN" --expected-sha256 "$RECEIPT"
python3 -B -m tme_lab --config "$EVAL" native-check-batch "$BATCH"
# 仅评价授权后：
python3 -B -m tme_lab --config "$EVAL" native-score "$BATCH" --format json
python3 -B -m tme_lab --config "$EVAL" native-replay "$BATCH" --expected-sha256 "$REPORT"
```

[可执行演练](../tests/test_native_end_to_end.py)中的 `Batch` 只模拟上述文件结构，不作为真实导出工具。参考证据与新结果分离：`lab.results.reported()` 按来源回读；`lab.results.compare()` 只接受独立摘要匹配的同批报告。请同时遵守[入库规范](../benchmarks/INTAKE.md)。
