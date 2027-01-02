# 基线来源和复测计划

这些表回答“哪个协议需要复测哪个对照、材料还缺什么”。**不是执行队列。** 所有计划均为 `pending / execution_authorized=no / not_run`。没有启动方法、读取留出真值或验证上游原件。论文原报、作者预测重评和本地实跑不能互换。

## 从协议找到基线

| 记录 | 主键及用途 |
|---|---|
| [复测范围](../experiments/baseline_plans/retest.tsv) | 36 个 `entry_id` 各绑定一个 `dataset_id` 与原始 `protocol_id`。复测条件、论文口径、主基线和材料缺口按协议保存。 |
| [关联](../experiments/baseline_plans/links.tsv) | 182 个 `link_id`，即本批 `entry_id__model_id`。角色包括 36 个主基线、129 个次基线，以及 13 个评价工具关联和 4 个仅供参考的关联。 |
| [计划](../experiments/baseline_plans/queue.tsv) | 165 个 `queue_id`，等于相应的主、次 `link_id`，涉及 44 个不同模型标识。按 `protocol_id` 和 `dataset_id` 复核，不能凭模型名跨协议合并。 |
| [来源](../third_party/sources.yaml) | 按 `model_id` 查 `baseline_evidence`，再以非空 `source_id` 查 `sources`。文献标签、源文件名和符号只用于定位，不能当成本机可读文件或可执行入口。 |

三表为 UTF-8 TSV。`dataset_id` 对应源清单的 `dataset_uid`；`benchmark_id` 由 `links.tsv` 保留。`source_*`、`key_gap`、`execution_mode` 和优先级是原清单的陈述，不是本工程准入或操作指令。源表中的 `present`、`ready_to_adapt`、`author_predictions_available` 不证明在本机可用。`source_original_stage_material_status` 仅说明上游阶段；空白表示原表没有另列，不代表已就绪。来源协议 ID 按原文保留，包括旧版本标记，不用于拼接文件路径。后续若同一入口有多个版本，以 `(entry_id, dataset_id, protocol_id, model_id)` 分开定版，不覆盖本批 ID。

在仓根只读查找，例如检查 CellOT 所属的一条计划：

```python
import csv
from pathlib import Path
from data_pipeline.local import mapping, read

root = Path.cwd()
catalog = mapping(read(root / 'third_party/sources.yaml'))
with (root / 'experiments/baseline_plans/queue.tsv').open(encoding='utf-8', newline='') as f:
    plans = csv.DictReader(f, delimiter='\t')
    plan = next(p for p in plans if p['queue_id'] == 'perturbation_sciplex__CellOT')
ref = catalog['baseline_evidence'][plan['model_id']]
print(plan['protocol_id'], plan['plan_type'], plan['execution_authorized'])
print(ref['source_id'], ref['source_version'], ref.get('method_id'))
```

计划位于 `experiments/baseline_plans/`，不是 `experiments/paper/` 下的预测实验。旧 `overview` 只计代码来源、已登记方法和旧实验；`check` 不代替本批逐行检查。运行 `python -B -m unittest discover -s tests -p test_native_baselines.py -v` 核对来源、关联、计划和范围；整合树另与原生协议索引的 36 个三元组及 `scope` 逐一核对。

## 先判断能否比较

| `plan_type` | 数量 | 边界 |
|---|---:|---|
| `protocol_setup_only` | 92 | 15 项 `input_only` 资源没有评分资格。即使源状态只写缺权重或缺流程，也必须先审议评分协议。 |
| `retest_candidate` | 72 | 71 条常规范围及 1 条仅限 WMC 的候选。复测不等于必须重训；固定打分器、冻结表示、拟合模型分开。先解决来源、协议、许可和方法缺口。 |
| `author_reference_only` | 1 | response_deeppt 只记录作者 EMS 预测参考，不是已取得 ENLIGHT 模型。DeepPT 是上游图像到表达阶段，仅在关联表；本协议输入是作者预测表达，8 个单元分别评估，不宣称图像端到端表现。 |

frozen_embedding_wmc 限 `GSE193321_WMC_symbols`，不能扩大物种或命名空间、混用 4 层和 33 层权重。perturbation_sciplex 只含 sci-Plex3，不含 4i。cell_type_baron 绑定 Baron v0.2，不回退 v0.1。scANVI 使用训练标签的设置不得与无标签设置混比；SpaDo 不能多取初始类别真值。input_nsclc_geomx、input_nsclc_spatial 有训练脚本不等于拿到固定系数，pfs_nsclc_immunotherapy 连续评分不补猜分组阈值。

除 response_deeppt 的既有作者参考外，其余 35 项均未证明与论文协议等价。若后续批准复测，按同一版本冻结输入预算、成员与折、处理、标签使用、对照、种子、选模、失败分母及指标；单独核验代码、数据和权重许可。方法只交预测，按原生协议由独立评价端复核。此处没有训练、计分或排名许可。

## 去重与版本冲突

`baseline_snapshot` 记载离线汇总清单的版本和文件摘要。主依据是 48 项模型来源、182 项数据集关联、165 条计划以及协议、复测表。历史下载说明只补充可对应的仓库和短版本，不把其中额外工具变成计划。移除机器目录前缀，论文文件保留相对标签，旧工程名在说明性文本中写作“来源协议”。证据字段中列出的源表名是版本内定位符，不是运行依赖。

- **代码版本**：在本批以仓库坐标（GitHub 所有者/仓库忽略大小写；否则按归档地址或本批独有目录标签）与带类型的完整版本值分组。跨清单只在仓库和完整 Git 提交相同且记录不冲突时复用。目录名、短提交号、同篇论文及入口 SHA-256 都不能单独证明源树相同；入口摘要仅在同一来源内指向所列文件。旧本地 `source_sha256` 的算法见[来源说明](../third_party/README.md)。
- **来源与角色**：48 项中 45 项曾标为 `present`，其中 43 项指向 40 个代码来源，另有 1 项配方记录和 1 项作者预测；3 项配方未定位。后 5 项的 `source_id` 为空，不伪造代码仓库。scVI、scANVI、MultiVI、totalVI 共用 scvi-tools，不合并模型。Harmony 主记录只有仓库元数据，`additional_evidence` 另列 scIB 包装；scIB 评价工具不进复跑队列。22 项 `repository_reference` 没有核验执行入口。`ComBat_sva` 是 `ComBat` 的别名；MNN 和 fastMNN 不是别名。
- **许可与范围**：保留原 14 份本地记录与 11 条外部记录，不覆盖指纹、许可文件或原 `scope`。40 个新清单里的代码来源仅复用 1 条，另增 39 条外部记录，共 64 条。新增记录的 `source_entry_reference` 仅表明定位到源码文件，`repository_metadata_only` 只见仓库说明；均未复核实体。BANKSY_py、scvi-tools、harmony 的许可标签来自旧批次 GitHub API 记录，未经法律审核；`null` 或 `NOASSERTION` 不是自由使用许可。上游原件、权重和预测均不入 Git。

| 与旧记录的交集 | 处置 |
|---|---|
| CellOT | 同仓、同完整提交 `522d2b953da8…`，沿用 `cellot`。仅确认来源身份，不证明两批文件覆盖一致。 |
| CellCharter | 同仓不同提交，旧 `be3e7e87de26…` 与新 `636c41d9f1c4…` 分列，不把旧版许可转授给新版本。 |
| SpaceCat | 旧记录有完整提交，新记录只给特征提取文件摘要；下载说明的短版本虽匹配，也不等同完整 LASSO 流程。 |
| GraphST、BayesSpace、DeepST、SpaGCN | 旧本地快照缺上游提交，不能拿本地代码指纹与新 Git 提交直接比较。分别保留，新记录用 `overlap` 指回旧记录。 |

[方法登记](../methods/registry.yaml)中本批基线均无执行入口；自研 [TME-JEPA 的合成训练入口](../methods/tme_jepa/README.md)不属于基线复测，也不改变 `planned` 状态。`method_id` 仅 CellOT 可按来源绑定；GraphST、CellCharter 用 `related_method_id` 保留名称联系，不借用旧版本适配或许可。另 7 项（`tme_jepa`、`ridge`、`persistence`、`staig`、`virtues`、`nicheflow`、`kronos`）没有在本批找到等价模型记录。新角色暂不登记为方法，不为论文、配方、评价器或尚未确认任务接口的源码生成适配器。
