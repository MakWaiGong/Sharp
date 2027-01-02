# 先选科学问题，再选评价范围

[原生接口](native_benchmarks.md) · [范围登记](../benchmarks/native/registry.json) · [成绩证据](score_evidence.md) · [入库门槛](../benchmarks/INTAKE.md)

**9 个问题、21 个候选评价范围、15 个仅输入资源。** 一个问题可有多份协议；入口数不等于任务数、独立队列数或验收数。这里按输入预算、预测对象和独立终点分流，不是运行白名单或排行榜。下表短号只用于导航，程序使用档案中的 `task_key` 和登记中的 `entry_id`、`protocol_id`。

## 九项任务

| 导航 | 问题与档案 | 候选评价范围 | 交付什么，在哪里读出 |
|---|---|---|---|
| I1 | [空间域识别](../benchmarks/tasks/spatial_domain_identification/README.md) | `spatial_domain_dlpfc`、`spatial_domain_osmfish`、`spatial_domain_starmap` | 逐点域簇 → 切片或标本 ARI、NMI；DLPFC 给定域数，两种小鼠标本不给。 |
| I2 | [细胞类型注释](../benchmarks/tasks/cell_type_annotation/README.md) | `cell_type_baron`、`cell_type_xin`、`cell_type_segerstolpe` | 逐细胞类型 → 留出供体 Accuracy、Macro-F1。 |
| I3 | [跨批次整合](../benchmarks/tasks/batch_integration/README.md) | `batch_integration_lung` | 联合拟合的细胞向量 → 类型保留与类型内批次混合两个 ASW 分量。 |
| I4 | [RNA → 蛋白丰度预测](../benchmarks/tasks/rna_to_protein_prediction/README.md) | `rna_to_adt_citeseq` | 留出批次的细胞 × ADT → 全元素 MAE、逐蛋白相关宏均值。 |
| I5 | [冻结细胞表征评价](../benchmarks/tasks/frozen_cell_embedding/README.md) | `frozen_embedding_wmc` | 不在目标集拟合的向量 → 两项 ASW；仅 WMC，149 单元、57,216 个 ID。 |
| II-A | [扰动后细胞分布预测](../benchmarks/tasks/perturbation_distribution_prediction/README.md) | `perturbation_kang`、`perturbation_gbm`、`perturbation_sciplex` | 非配对群体 → 分实验和条件报 MMD、均值距离与相关；最后一项仅 sci-Plex3。 |
| III-R | [治疗响应预测](../benchmarks/tasks/treatment_response_prediction/README.md) | `response_nsclc_immunotherapy`、`response_melanoma_prcr`、`response_melanoma_pre`、`response_melanoma_tcells`、`response_melanoma_hugo`、`response_urothelial_compass`、`response_deeppt` | 响应概率或获准的固定评分 → 单元内 AUROC、AP；概率另报 Accuracy。预测表达至响应的 8 个外测单元不混池。 |
| III-D | [无远处复发生存风险](../benchmarks/tasks/drfs_risk_prediction/README.md) | `drfs_breast_neoadjuvant` | 连续风险 → 按 DRFS 可比患者对算 C-index。 |
| III-P | [无进展生存风险](../benchmarks/tasks/pfs_risk_prediction/README.md) | `pfs_nsclc_immunotherapy` | 连续风险 → 按 PFS 可比患者对算 C-index。 |

相同算法不决定任务归属。例：编码器可在目标集联合拟合时选 I3，要求冻结且评 WMC 时选 I5；两者共用指标也不共享分母。预测表达作**输入**、二元响应作**输出**时选 III-R；若输出是表达，须另找对应协议。DRFS 和 PFS 虽共用 C-index，但事件定义不同，分别建档。

## 24 个研究方向的去向

原方向码只保留溯源意义。下列英文候选名是问题描述，不注册新入口；一个入口在不同方向被复用时只计一次。未纳入的方向不因已有论文、表格或模型而取得评价能力。

| 来源方向 | 问题 | 去向及尚需区分的条件 |
|---|---|---|
| T1a | 空间域识别 | I1。无监督簇和有监督区域分类分开；不给标签调参。 |
| T1b | 空间基因补全 | 候选 `spatial_gene_imputation`。按基因留出，先约定参考细胞与可见基因；不混同已测去噪。 |
| T1c | 空间表达重建 | 候选 `spatial_expression_reconstruction`。先规定降质机制与独立干净参考。 |
| T1d | 空间解卷积 | 候选 `spatial_deconvolution`。按 spot 估比例；实测、模拟和无真值代理分列。 |
| T1e | 细胞类型注释 | I2。逐细胞有监督预测，按供体留出；簇号不能代替作者类别。 |
| T1f | 无监督细胞聚类 | 候选 `cell_clustering`。输出簇号，簇数预算先定，不借注释选簇数。 |
| T1g | 跨批次整合 | I3，与 T4 的整合分支共用；不另建综合任务。 |
| T1h | 空间生态位辨识 | 候选 `spatial_niche_identification`。离散生态位与连续邻域组成向量先分终点。 |
| T1i | 病理图像到空间表达 | 候选 `histology_to_expression`。H&E 到表达需配准与独立测量；区域分类、响应分开。 |
| T1j | RNA 到蛋白丰度 | I4，与 T4 的丰度分支共用；反向预测须另审。 |
| T1k | 跨模态对应与切片配准 | 待拆分 `cross_modal_matching`。实体配对和坐标变换输出不同，需各自的对应证据。 |
| T1l | 空间超分辨率 | 候选 `spatial_super_resolution`。低分辨率输入须有同位置高分辨率参考。 |
| T1m | 微环境表型测量 | 测量优先 `tme_phenotyping`。说明表型、细胞分母与重复性；描述性研究不设预测榜。 |
| T1n | 细胞通讯推断 | 候选 `cell_communication_inference`。定义方向、相互作用分数和独立验证；共表达不是功能证据。 |
| T1o | 整体组织解卷积 | 候选 `bulk_deconvolution`。样本级组成与空间 spot 级比例分别评价。 |
| T1p | 病理图像分析 | 待拆分 `pathology_image_analysis`。先分分类、分割、检索，再定真值与单位。 |
| T1q | 遮挡空间区块预测 | 预研 `masked_spatial_block_prediction`。固定公共预测对象或读出，不比较不同模型内部的潜变量损失。 |
| T1r | 缺失模态恢复 | `missing_modality_recovery` 按方向分流。仅同细胞 RNA → ADT 复用 I4；其余另核配对层级。 |
| T1s | 有限活检推断 | `limited_biopsy_inference` 先作可见区域预算变体；若目标改为整份组织的新终点再建档。 |
| T1t | 微环境功能状态恢复 | 预研 `functional_state_recovery`。当前功能与未来状态分开；代理量不替代实测功能。 |
| T2 | 治疗后组织状态预测 | 同人纵向 `early_tissue_distribution` 尚需配对、时窗与独立组织终点。II-A 只提供非配对辅助问题，不替代该方向或[早期定位示例](../benchmarks/forecasting/early_localization_v1.yaml)。 |
| T3 | 治疗响应与生存 | 拆为 III-R、III-D、III-P。病理完全缓解若另有定义，不从上述分数推断。 |
| T4 | 整合与多模态对齐 | 分至 I3 和 I4；匹配、配准暂不纳入，向量与丰度没有共同总分。 |
| T5 | 基础表征评价 | I5 仅覆盖 WMC 冻结向量；有监督迁移按下游终点另归属。 |

## 15 个仅输入资源

这些登记为 `scope=input_only`、`task_key=null`，只描述候选输入，不承诺本机存在或已准许读取。即使保留来源协议 ID、分区信息或论文数字，也**不接受评价、计分或排名**。接入前须另核授权、真值、身份、参考范围、划分、预算和计分版本。

| 输入入口 | `dataset_id` | 不计分的边界 |
|---|---|---|
| `input_tonic_imaging` | `tnbc_tonic_imaging` | 影像、患者和时点说明不构成已验证的结局映射。 |
| `input_nsclc_geomx` | `nsclc_dsp_GSE221733` | ROI 视图不等于患者级 PFS；不报 ROI 响应分。 |
| `input_nsclc_spatial` | `nsclc_spatial_GSE271689` | DCC 数据缺已验证的患者与结局对应。 |
| `input_pancreas_atlas` | `scib_GSE81076` | 胰腺表达资源，不拆分论文整合总分。 |
| `input_islet_diabetes` | `scib_GSE86469` | 胰腺表达资源，不代入 I3 名册。 |
| `input_bone_marrow` | `scib_GSE120221` | 免疫表达资源，未建立本范围独立评分。 |
| `input_mouse_hematopoiesis` | `scib_GSE107727` | 免疫表达资源，批次范围另核。 |
| `input_healthy_pbmc` | `scib_GSE115189` | 免疫表达资源，细胞类型参考另核。 |
| `input_blood_dendritic` | `scib_GSE94820` | 免疫表达资源，不能接用其他队列评价标签。 |
| `input_neural_atlas` | `scib_scarches_GSE110823` | 脑组织表达资源，整合与参考映射须分清。 |
| `input_single_cell_platforms` | `multivi_GSE132044` | 仅 RNA；不具备配对 ATAC 真值，不能当跨模态评价。 |
| `input_monkey_lung` | `uce_GSE156755` | 表征输入，不是 WMC 名册。 |
| `input_rodent_spleen` | `uce_GSE132642` | 表征输入，不是 WMC 名册。 |
| `input_chick_retina` | `uce_GSE159107` | 表征输入，不是 WMC 名册。 |
| `input_chick_heart` | `uce_GSE149457` | 表征输入，不是 WMC 名册。 |

## 如何使用档案

1. 在可信仓根用 Python 3.10+、PyYAML 6 运行 `python -B -m tme_lab check` 只查工程。用 `Lab().tasks.list_native()` 查登记；核对任务键、范围、原协议 ID 和摘要，不把来源文件里的状态解释为本平台授权。协议 ID 中保留的旧记号只用于识别版本，不要求旧环境。科学依赖及数据形态见每页第 11 节所链契约。
2. 分别核对输入、训练、运行和评价许可。任务端按**已冻结**的分区及名册供给最小视图；`test` / `all` 不返回真值。任何含答案的混装产品先经保管方授权拆分，缺件即停，不自动下载。不得从公开人数、种子或示例重建正式成员。
3. 方法只交预测。按[原生接口](native_benchmarks.md)用 `submit_native` 封存，独立留存回执；未获回执先查账，不覆盖重交。评价端 `check_native_batch` 不开答案；另获授权的 `score_native` 和 `replay_native` 才可读真值。拒收错折、漏项和越界输入；失败与不可定义分别留证，不能删例补分。
4. 第 08 节是来源记录的**口径示例**，全部原报及定位按[分源表](score_evidence.md)查询。比较前须同版本、同名册、同预算、同统计量并独立复核。20 个范围尚需同协议基线复测；余下的作者 EMS 记录仅为既有预测重评。没有在此重读全部论文、附件或重跑模型。
5. 第 12 节按协议保留待审行；`data_version=null` 表示尚未冻结，**未验收**不是日期。准入 `pending` 独立于数据、工程、文献、原协议复现与公平排名。申请正式验收时按[规范](../benchmarks/INTAKE.md)补真实日期、版本、各范围证据及回退记录，同步第 13 节；不把合成测试、来源平台的验收或候选档案计作正式通过。

### 只查来源的例子

在仓根查 DLPFC 的文献记录，不打开样本、提交或真值：

```python
from tme_lab import Lab

lab = Lab()
main = lab.results.reported(kind='paper_current', entry_id='spatial_domain_dlpfc')
extra = lab.results.reported(kind='spatial_supplement', task_key='spatial_domain_identification')
print(main['count'], main['rankable'], extra['counts'])
```

前者只取明确关联该入口的 6 行；后者是整个空间域任务的补充来源，不能把补充表的每一行都算作 DLPFC 成绩。两个表里都能见到 ARI 0.60，但一个是 STAGATE 单片，另一个是 GraphST 十二片中位数。空关联只说明该查询没有匹配，不能从相邻队列借数。
