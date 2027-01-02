# III-R · 治疗响应预测

任务键：`treatment_response_prediction` · [任务分流](../../../docs/native_task_map.md) · [临床契约](../../../docs/contract_clinical.md)

## 01 任务概述

在各协议允许的时点和测量预算下，预测患者对指定方案的二元响应。实测表达、治疗前细胞集合及作者预测表达都是**不同输入条件**，不能混榜。后者仅评价“预测表达 → 响应”，不训练或评价“图像 → 表达”。临床事件风险另见 [DRFS](../drfs_risk_prediction/README.md) 与 [PFS](../pfs_risk_prediction/README.md)。

## 02 任务定义

患者是划分和防泄漏单位，按冻结 `sample_ids` 的评价键精确提交。需患者聚合的协议先按规定聚合，不能自定重复样本权重。每个键给出响应概率，外测两项还可改交固定连续评分；高值均表示更可能响应。无细胞级或病灶级投票。训练、验证监督单独提供；评价端保管测试响应。终点冲突不得猜测、取多数或改作阴性。

## 03 参考论文与方法

| 范围 | 来源对照与角色 |
|---|---|
| NSCLC 免疫治疗 | `XGBoost_gene_sets`；TIDE 是原文比较项，目录名不能证明得到完整评分器。 |
| 黑色素瘤 PRCR、PRE 外测及 Hugo | IMPRES；RFC-Seq 与 RFC16 仅有合并范围参考。 |
| 黑色素瘤 T 细胞 | `scCURE_response` 待核其输入条件；原研究另有 CD8 状态比值关联。不能引入治疗后参考。 |
| COMPASS | COMPASS，只有任务级相对改善，不能按队列分配。 |
| DeepPT | DeepPT 是上游预测表达来源，ENLIGHT 的作者 EMS 是既有预测对照，不证明已在本地运行任一模型。 |

出处及版本以[分源说明](../../../docs/score_evidence.md)和下列记录定位；未逐件实读全部正文、修订和附件，未重核代码、预训练覆盖、权重或许可。固定评分器的同协议复测不一定要求重训。

## 04 数据集

| 入口 | 数据 ID | 来源记录的视图、时点与标签 |
|---|---|---|
| `response_nsclc_immunotherapy` | `nsclc_anti_pd1_GSE126044` | NSCLC，治疗前每人一份活检；16 × 18,720，来源基因名排除 27 列。responder=1，non-responder=0。 |
| `response_melanoma_prcr` | `melanoma_GSE91061` | 黑色素瘤，限 Pre；49 × 22,187，Entrez ID。PRCR=1，SD/PD=0，排除 UNK。 |
| `response_melanoma_pre` | `melanoma_icb_GSE115821` | 严格 PRE，11 份样本按患者取原计数算术均值，7 × 75,225，排除 28 列；2 名 R、5 名 NR，一人一票。仅去 `.bam` 后精确对齐，同患冲突拒收。 |
| `response_melanoma_tcells` | `melanoma_tcells_GSE120575` | 严格 PRE，19 人、5,928 个细胞、55,737 个特征；按患者保留细胞袋与既有平均 TPM。Responder=1，Non-responder=0，不用治疗后参考。 |
| `response_melanoma_hugo` | `hugo_GSE78220` | 治疗前 27 个表达行 × 25,268 特征；排除治疗中样本，同一患者的多份样本同组。完全/部分响应=1，疾病进展=0。行数不等于独立患者数。 |
| `response_urothelial_compass` | `compass_GSE176307` | ICB 客观响应，bulk RNA-seq，89 × 58,387；按官方患者键与来源样本映射。CR/PR=1，SD/PD=0，排除 NA；不得据任务级论文补推时点。 |
| `response_deeppt` | `enlight_deeppt_zenodo` | DeepPT 已预测表达，保留作者尺度，不推断 counts、TPM 或对数底；完全相同的患者列键取算术均值。沿用作者二元标签，不改释为 RECIST 或 OS/PFS。 |

以上为协议描述，不是实读计数。保持原尺度，按协议排除重复特征名的所有副本与完整日期样式列。不同特征命名空间不得按位置拼接。精确成员、名册摘要、获准产品与各折实际人数仍须单独核验。

## 05 评价指标

- `roc_auc` ↑：单元内正负键对中正例评分更高的比例，并列计 0.5，分母 `n正 × n负`。`average_precision` ↑：同分成组，按阈值下降累计 `Σ(召回增量 × 当前精确率)`；不是梯形 PR 面积。若只含一个类别，两项均为 `null`，不作为完整成绩。
- 概率须有限、位于 `[0,1]`；另报 `accuracy` ↑，以 `p≥0.5` 判响应，分母为该单元全部测试键。只有黑色素瘤 PRE 外测和 DeepPT 可用有限 `scores` 取代 `probabilities`；二者不得同时提交，分数不猜阈值、不报准确率。
- 报单元、折、有效键数和类别覆盖。错键、重复、漏报、非有限数或不合规输入拒收。全部规定单元和名册齐全且必需指标有定义才完整。差分例：恰一正一负、概率均为 0.5 时三项均为 0.5；连续分支不应多出 Accuracy。独立复算误差与容差另核。

## 06 评测协议

| 范围 | 冻结策略 | 选模边界 |
|---|---|---|
| NSCLC 免疫治疗、黑色素瘤 PRCR、Hugo、COMPASS | 各队列内按唯一患者、seed 42、与标签无关的 60/20/20 留出；不重抽以凑双类 | 每个协议单独训练/验证，测试不选特征或阈值。 |
| 黑色素瘤 T 细胞 | 沿用固定 19 人的 11/4/4，seed 42，按 `Pre_Px` 交一人一次 | 同患细胞袋、均值及关联样本不能跨折；不做细胞随机留出。 |
| 黑色素瘤 PRE 外测 | 7 人全部外测，无训练或验证 | 冻结外部模型或先验评分器；不在此拟合任何变换、阈值。 |
| DeepPT | 8 个外测单元，均无训练、验证或种子搜索；第 08 节列全范围 | 逐药物、队列、癌种独立读出，不混池，不训练图像模型。 |

先审计患者跨库重叠、时点、共享训练资料、同人多样本和外测暴露；固定方法、选模与计算预算。不得把合并队列的论文结果折算给各入口，或把客观响应当作 TNBC 的 pCR。

## 07 表征与绘图

| 来源及面板 | 分类和所需信息 | 验证边界 |
|---|---|---|
| IMPRES Fig. 2B、各队列区分度表 | A：分协议、时点、单元、折列 AUROC/AP 与人数；B：曲线另需获准逐阈值汇总 | 未核齐原分组与中间量；不能由单个 AUC 还原曲线。 |
| CD8 病灶分析、分组 ORR | D：病灶水平或亚组关联，非患者独立预测 | 另列排除规则；不合成患者结果。 |
| EMS 分单元表 | A：沿用八单元分母，列两种排序指标 | 已有汇总仅作对照；须凭独立名册和预测才可新算，未重绘原图。 |

## 08 文献与基线成绩

**论文原报或来源摘录**，见[论文主表](../../evidence/paper_current.tsv)与[任务级参考](../../evidence/task_reference.tsv)。前六个范围均待同协议基线复测，未取得本平台实测对照。

| 来源范围 | 记录与统计量 | 限制 |
|---|---|---|
| NSCLC 免疫治疗 | 16 人整队列外测 AUROC：XGBoost 基因集集成 0.96、TIDE 0.84。 | 不是队列内部留出；与 NSCLC PFS 共享的合并 ORR 另属分组关联。 |
| 黑色素瘤 PRCR 与 Hugo 共同 | 原文合并划分 108 训 / 25 测；RFC16 AUROC 0.88、RFC-Seq 0.87。 | 只有一组来源记录，不复制成两个单队列成绩。 |
| 黑色素瘤 PRE 外测 | IMPRES Fig. 2B：anti-CTLA-4 亚组 0.97，anti-PD-1 亚组 0.81（AUROC；来源记 10、31 例/样本）。 | 治疗前与治疗中混合，样本映射未逐一核实，不是 7 人 PRE。 |
| 黑色素瘤 T 细胞 | CD8 状态比值病灶 AUROC 0.87；排除 6 个指定病灶后 0.95。 | 含基线与治疗后材料，不是 PRE 患者级留出。 |
| COMPASS | COMPASS 在 16 队列、1,133 人留一队列设计下，平均 Accuracy 改善 8.5%、AUPRC 改善 15.7%。 | 任务级改善，不是本队列绝对分值、百分点或当前 AP。 |

**作者预测重评，独立于原报及本地复跑。** [EMS 16 条原精度记录](../../evidence/author_prediction.tsv)按数据、评价范围、单元与测试人数关联至 DeepPT；原报告未声明 `protocol_id`。下表仅为便读而四舍五入至 4 位小数。8 个单元共 234 条单元内观测，不据此推断 234 名独立患者。无需为引用这份对照重新训练，也不把历史汇总当作新提交或回执。

| 外测单元 | 单元内人数 | AUROC | AP |
|---|---:|---:|---:|
| `ALKi_Alectinib` | 8 | 0.5000 | 0.5595 |
| `ALKi_Crizotinib` | 6 | 1.0000 | 1.0000 |
| `PARPi` | 13 | 0.5500 | 0.5269 |
| `Trastuzumab_1` | 64 | 0.6363 | 0.5640 |
| `Trastuzumab_2` | 85 | 0.4957 | 0.5228 |
| `Bintrafusp_cesc` | 16 | 0.5636 | 0.4064 |
| `Bintrafusp_hnsc` | 33 | 0.7005 | 0.4268 |
| `Bintrafusp_lung` | 9 | 0.8750 | 0.5000 |

## 09 自研方法表现

未测。将来按每个单元与输入预算记录独立运行 ID、冻结评估键、阳性和阴性数、失效项及不确定性；不得平均不同药物的结果后宣布全队列优势。

## 10 消融实验

拟在黑色素瘤 T 细胞队列的既有许可内比较“患者均值”与“均值加细胞集合”，保持患者划分、基因、训练与验证预算相同，按测试患者配对。只有 4 名测试患者，不以细胞数量扩大统计样本；未知类别支持时保留未定义状态。未执行。

## 11 API 使用

见[原生接口](../../../docs/native_benchmarks.md)与[临床契约](../../../docs/contract_clinical.md)。获准后 `lab.tasks.open('response_deeppt')`，`get_split()` 核八单元，`load('test', unit_id=...)` 取单元内预测表达，`targets=None`。训练与验证存在时须独立导出。预测 `units` 下按单元交 `sample_ids` 和指定的 `probabilities` 或 `scores`。

`submit_native` 留存回执；`check_native_batch` 不读响应，只做授权范围和完整性预检；`score_native`、`replay_native` 须另获评价授权。黑色素瘤 PRE 外测还须在保管侧核 11 份来源样本到 7 人的映射及标签一致性；DeepPT 不接受选报子单元。范围见[建设验收](#建设验收)。

## 12 已知问题

**协议准入**：`pending`。各队列的授权、患者同源关系、受控导出、终点确认与真实回放待核。小样本或单类测试限制区分度；不改划分补救。预测表达外测不能证明上游图像模型独立性。

### 建设验收

**验收日期**：未验收

| 协议 | 数据版本 | 数据 | 工程 | 文献 | 原协议复现 | 公平排名 | 证据与限制 |
|---|---|---|---|---|---|---|---|
| `T3_nsclc_anti_pd1_GSE126044_zplatform_v1` | `null` | 待核 | 待核 | 待核 | 未评估 | 未评估 | [response_nsclc_immunotherapy](../../native/protocols/T3_nsclc_anti_pd1_GSE126044_zplatform_v1.yaml) 内部划分非原文外测。 |
| `T3_melanoma_GSE91061_zplatform_v1` | `null` | 待核 | 待核 | 待核 | 未评估 | 未评估 | [response_melanoma_prcr](../../native/protocols/T3_melanoma_GSE91061_zplatform_v1.yaml) 限 Pre，须核患者与排除项。 |
| `T3_melanoma_icb_GSE115821_zplatform_v1` | `null` | 待核 | 待核 | 待核 | 未评估 | 未评估 | [response_melanoma_pre](../../native/protocols/T3_melanoma_icb_GSE115821_zplatform_v1.yaml) 仅 7 人外测，待核患者聚合。 |
| `T3_melanoma_tcells_cellbags_response_v1` | `null` | 待核 | 待核 | 待核 | 未评估 | 未评估 | [response_melanoma_tcells](../../native/protocols/T3_melanoma_tcells_cellbags_response_v1.yaml) 细胞袋与患者均值需同折。 |
| `T3_hugo_GSE78220_zplatform_v1` | `null` | 待核 | 待核 | 待核 | 未评估 | 未评估 | [response_melanoma_hugo](../../native/protocols/T3_hugo_GSE78220_zplatform_v1.yaml) 多样本同患应保持同组。 |
| `T3_compass_GSE176307_zplatform_v1` | `null` | 待核 | 待核 | 待核 | 未评估 | 未评估 | [response_urothelial_compass](../../native/protocols/T3_compass_GSE176307_zplatform_v1.yaml) 仅客观响应，缺单队列原报。 |
| `T3_enlight_deeppt_predicted_expression_response_v1` | `null` | 待核 | 待核 | 待核 | 未评估 | 未评估 | [response_deeppt](../../native/protocols/T3_enlight_deeppt_predicted_expression_response_v1.yaml) 预测表达至响应，八单元独立。 |

## 13 更新记录

- 候选整理：按二元终点合并导航，不合并队列；区分治疗前细胞、表达、预测表达及 EMS 证据。见[建设验收](#建设验收)。
