# 分源成绩：如何查证，哪些不能比较

这里的 **941 行是来源记录，不是 941 次实验、941 个方法或一张排行榜**。没有本地模型实测、协议准入、原协议复现或公平排名结论。只读检索不打开原件、真值、运行目录或配置，不发起网络请求。

## 按入口、问题或来源查

在可信项目根运行。`reported` 是 `lab.results.reported` 使用的[查询实现](../analysis/references.py)，`project` 指向项目根，不是数据盘。

```python
from analysis.references import reported

pool = reported('.', kind='paper')
assert pool['counts'] == {'paper_current': 217, 'paper_internal': 265}

view = reported('.', entry_id='perturbation_sciplex', kind='paper_current')
print(view['entry_links']['perturbation_sciplex']['protocol_id'])  # 入口关联，不是论文采用此协议的证明
for row in view['records']:
    print(row['evidence_type'], row['experiment_setting'], row['n_source_rows'],
          row['method_variant'], row['metric'], row['value'], row['sd'], row['limitation'])

context = reported('.', task_key='treatment_response_prediction', kind='task_reference')
assert context['count'] == 2 and not context['entry_links']
```

- `kind` 取下表一项，或 `paper` 查首两表的并集；不传则查全部。`count` 是命中的行数，`counts` 按实际分表计数，不另加并集。结果保留表内顺序，不自动选优、计算差值或合并均值。
- `entry_id` 只匹配原表明确列出的入口；共享记录保留完整 `entry_ids` 和 `linked_protocol_ids`。在两个入口分别检索可看到同一个 `record_id`，合并查询结果须按它去重。总体参考和候选表不靠论文名、方法名或相似数据名挂到某个入口。
- `task_key` 是检索主题。对有入口的记录按来源入口关联；15 个输入资源无评测键。对无入口的资料按 `topic` 查，可能是候选方向或外部任务名，不表示新增本地协议。三个条件取交集；入口和任务必须在**同一关联**上成立。合法但无记录的查询返回 0，不代表测得零分。未知入口、未知 `kind` 或非法标识被拒收。
- `records` 逐条保留来源字段及原始精度。`value`、`fold_mean`、`fold_sd`、`scaled_overall_recomputed` 等保留文本，百分数不自动换算；空字段不补零。HEST 沿用原来的十个数值列。`evidence_type`、`limitation`、`direction` 和 `prior_review`（如有）是阅读提示；`comparison_policy` 是上游原文，不是本平台许可。所有行均为 `local_model_execution=false`、`directly_comparable=false`、`rankable=false`。

本地 `entry_id` 和 `associated_entry_ids` 使用[任务地图](native_task_map.md)中的语义名；上游快照摘要、`source_rows` 中的原始行定位、研究编号和数值不跟随重命名。旧定位符不是可调用的 API。

## 来源与去重

| `kind` 与文件 | 行数 | 解释与限制 |
|---|---:|---|
| [paper_current](../benchmarks/evidence/paper_current.tsv) | 217 | 19 个入口、227 次关联；包括附件汇总、联合队列和旁证。不是 227 个独立值。 |
| [paper_internal](../benchmarks/evidence/paper_internal.tsv) | 265 | 482 条日期快照扣除逐字段相同的当前 217 条。仅关联输入资源，不授予评分能力。 |
| [author_prediction](../benchmarks/evidence/author_prediction.tsv) | 16 | response_deeppt 作者 EMS 预测的既有重评，8 个药物或队列单元各报 AUROC、AP 及样本数。不是本次重评或重训。 |
| [task_reference](../benchmarks/evidence/task_reference.tsv) | 9 | COMPASS 16 队列平均改善 2 项、MultiVI 另一配对数据 1 项、UCE Tabula Sapiens v2 相对提升与绝对值 6 项。相对改善不是百分点。 |
| [spatial_supplement](../benchmarks/evidence/spatial_supplement.tsv) | 28 | MPP001、MPP016–042。DLPFC 中位数与均值分列；STARmap 的改初始化 0.742 仅见 MPP017 旁注。PDAC-B 的 5 个代理比例与 12 个模拟误差分开，不作真实切片误差。 |
| [clinical_context](../benchmarks/evidence/clinical_context.tsv) | 2 | MPP059 为预测敏感者占比而非准确率；MPP065 为跨队列汇总，不拆到单一队列。独立于上面 9 项。 |
| [hest](../benchmarks/evidence/hest.tsv) | 26 | 官方说明快照，26 个模型各有来源平均列及 9 个组织列，共 260 个系数。保留提交号、行号和原表标签，不重算平均。 |
| [gene_imputation](../benchmarks/evidence/gene_imputation.tsv) | 120 | 预印本 v1 表 3，基因五折；5 个数据集 × 8 个方法 × 3 项指标，保留 SD 和原标记。 |
| [cellworld](../benchmarks/evidence/cellworld.tsv) | 187 | 预印本 v1 表 6，注释、邻域组成、监督区域预测分开；区分线性探针与微调。用全部下游细胞选特征，不是严格折内选择。 |
| [openproblems](../benchmarks/evidence/openproblems.tsv) | 71 | 历史页面客户端算法复算，保留版本、参数组及 14 个控制项；36 行存在缺失补零。不是论文原报、实时排名或本地模型复跑。 |

独立性能登记表 65 行中已有 35 行通过 `perf_id` 关联回主表，附加 `reported_extra` 与 `caveats`，不再次计数；余下 28 + 2 行单列。原报为 0 的 CaSTLe 结果仍为 0。预印本未经本次正式版核验；`prior_review` 只转述已有核对范围，不表示本次重新阅读论文。IMPRES、Sade-Feldman 的相关数值沿用来源表，未据全文重核；TONIC 的治疗中 0.90 此前仅核到摘要。

## 不能跨越的比较边界

1. 只在原来源、队列、时间点、单位、划分、输入、候选范围、预算、分母、统计量及评价规则一致时解读同组对照。**不跨论文、队列、药物、协议或证据级别直接比较。** 当前 21 个来源范围中 20 个仍需同协议基线复测；剩余 response_deeppt 也只提供分单元重评参考。其 `protocol_id` 是交接表根据范围、队列与样本数做的关联，作者原报告未声明该 ID。预测表达→响应不等于图像→表达训练。
2. perturbation_sciplex 的 39 条源关联中，`outside_scope_4i` 21 条不属于当前 sci-Plex3；其余 18 条为 sci-Plex3 附件汇总。T2 共 81 条，按实验与 IID/OOD 分列；`n_source_rows` 是附件统计行数，不是患者人数。GBM 的 20 行与 70 行不可混排，`sd` 不是置信区间。平均、恒等、随机等参考项不删，不自动参排。
3. T4 共 307 条 scIB 图谱综合分（其中 batch_integration_lung 关联 68 条），不是单 GSE 的 ASW。rna_to_adt_citeseq 的 22 项抗体前景分类 AUC 不是 RNA→ADT 丰度误差。frozen_embedding_wmc 的 Norn 标签重获比例不是 WMC 的冻结表征 ASW。
4. 合并队列 AUROC 不拆给 response_melanoma_prcr 和 response_melanoma_hugo；response_nsclc_immunotherapy 与 pfs_nsclc_immunotherapy 共享的 ORR 不是单队列 AUROC 或 C-index。分组生存率、PPV 和 HR 不等于患者风险排序能力。response_urothelial_compass 没有本队列原报，不能借 COMPASS 总体改善填补。

## 如何回查

[快照索引](../benchmarks/evidence/index.json)记录 14 份源表的相对位置、行数和 SHA-256，另列 36 个入口的来源协议 ID、版本和原 YAML 摘要。`source_commit` 标记只读来源基线；`origin=task_map_snapshot` 的四份补充表依各自摘要定位。`version_tag` 是协议 ID 的版本后缀，`version` 仅在原文另有声明时填入，不能用 schema 版本补造。来源摘要不代表本地转换后文件的摘要，更不替代数据授权。

`snapshot_file` + `snapshot_row` 是上游表及行号（表头为第 1 行）；`pool_row` 可回查 482 条原池。`source_table` + `source_rows`、`source_location`、`source_url` 等进一步指向原记录或图表。无原始 ID 的表以 `kind:行号` 作快照内 `record_id`，不是作者 ID。路径仅保留相对线索，作者报告保留文件名、摘要及 `#/summary/…` 定位；这些字符串都不是运行期读取路径。

查询只按已锁定索引读取入选的仓内 TSV，校验独立文件与字节摘要。请保留 UTF-8、LF；更新快照需重审来源、去重关系和索引摘要。复核命令：`python -B -m unittest discover -s tests -p 'test_native_references.py' -v`。这些检查验证转录和查询，不是论文入库、真实评价或排名验收。
