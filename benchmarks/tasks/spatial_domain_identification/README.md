# I1 · 空间域识别

任务键：`spatial_domain_identification` · [任务分流](../../../docs/native_task_map.md) · [输入与提交字段](../../../docs/contract_spatial.md)

## 01 任务概述

给定同一切片或标本的表达和空间坐标，能否把 spot 或细胞划分为与组织解剖结构一致的域？这是对眼前标本的传导式无监督识别，不是预测新切片、跨患者泛化、细胞类型注释或图像分割。

## 02 任务定义

每个空间单位独立建模，输出每个输入 ID 的一个簇标签。簇号没有预置生物学含义；评价方在预测封存后与参考分层或解剖区比较。模型不读参考表、答案派生特征或 H&E。

**域数预算并不相同**：DLPFC 的 `oracle_k=true`，按协议提供每片的真实域数（4 片为 5，另 8 片为 7），不提供逐点真值。两个小鼠标本均为 `oracle_k=false`，方法须自行选择簇数；参考区数不能拿来调参。

## 03 参考论文与方法

来源交接列 stDyer 为三项首要复测对象。GraphST、STAGATE、SpaGCN、SpaDo、BASS、CellCharter、DeepST 既有论文对照或参考；BANKSY、BayesSpace、CCST、PRECAST、SEDR、SpaceFlow、SpatialMGCN、stLearn 是其他候选。登记不代表已运行。作者推荐预处理和统一后处理须分变体。

来源版本与面板按[证据说明](../../../docs/score_evidence.md)和第 08 节查找。正文、附件、修订、源码版本和许可未逐件复核；不据摘要判定源协议等价。

## 04 数据集

| 入口 | 数据 ID | 协议记录的输入和评价参考（非本次实读） |
|---|---|---|
| `spatial_domain_dlpfc` | `dlpfc_humanpilot` | 10x Visium，12 张切片、47,681 个输入 barcode；47,329 个有层标注，另 352 个仍须预测。按切片与 barcode 联合对齐。 |
| `spatial_domain_osmfish` | `osmfish_mouse_cortex` | `SScortex` 仅源 `Valid=1`，4,839 个细胞 × 33 基因。参考为 `Region` 的 11 个解剖区，不是 `ClusterID` / `ClusterName`。 |
| `spatial_domain_starmap` | `starmap_mouse_visual_cortex` | `STARmap_20180505_BY3_1k`，1,207 个细胞 × 1,020 基因。参考为 `obs/label` 的 7 个解剖区，不用细胞类型文件。 |

两种小鼠测量沿用原表达与坐标尺度，不臆造微米换算；原文件混有答案，先做经批准的去标签投影。数据版本、坐标与表达键的双向核对及许可仍缺验收证据。

## 05 评价指标

- 主读出 **ARI ↑**。在有参考的点上作标签列联表；`A` 为各格内无序点对数之和，`B,C` 为行、列边际内点对数之和，`P=n(n−1)/2`。通常 `ARI=(A−BC/P)/((B+C)/2−BC/P)`，完全相同的分区不因簇编号改变而失分。不得把无可评点的情形当完美匹配。
- 辅读出 **NMI ↑**，自然对数、算术归一化 `2I(X;Y)/(H(X)+H(Y))`。逐单位列可评数、无标注数、失败数与原因。DLPFC 必须 **12/12** 片有效才列完整的等切片均值和中位数；不能把全体 spot 拼成一次评分。两项单标本分别汇总。
- 重复、缺失、额外 ID 或无效标签使整单位失败。来源允许的有效片诊断不能替代完整结果；原生预检拒绝不完整名册，全失败不报分。差分检查：仅交换簇名，两个指标应不变；删除一个无标注点也应拒收。浮点容差须在同版复核时留证。

## 06 评测协议

第 12 节三份协议都是固定评价集，仅 `all`、无折、无训练/验证/测试三分。不借参考标签选邻域、阈值、随机种子或最佳切片。不同切片不跨坐标系连边；先锁定算法版本、聚类后端、域数来源、随机性与资源预算，再核同源材料是否曾用于调参。改变域数预算或改作跨片预测须另审。

## 07 表征与绘图

| 来源及面板 | 分类和读出 | 新结果验证与原图缺口 |
|---|---|---|
| stDyer Fig. 2k、Fig. 5a；STAGATE 补图 S16 | A：同范围 ARI；按切片、标本与统计量分表 | 核对逐片数、均值和中位数；未核全量点表及原图，不能从均值还原散点。 |
| GraphST Fig. 2B–C 等空间图 | B：须有原坐标、点集及簇映射 | 先验方向、尺度与缺标掩码；选片依据、配色和原图再现待核。 |

## 08 文献与基线成绩

[主表](../../evidence/paper_current.tsv)按三入口分别关联 6、7、2 条；[补充分表](../../evidence/spatial_supplement.tsv)另存，不重复计入。以下均为来源摘录，非本平台复算、复跑或排名。

| 原范围 | ARI 原报与定位 | 不能换用的口径 |
|---|---|---|
| DLPFC | stDyer Fig. 2k：12 片均值 stDyer 0.612、GraphST 0.538。GraphST Fig. 2B–C 单片 151673：GraphST 0.64、Seurat 0.29、Giotto 0.34；STAGATE Fig. 2c 单片 151676 为 0.60。 | GraphST Fig. 2A（补充记录 MPP001）的 12 片中位数 0.60 并非均值，亦不是 STAGATE 的单片值。 |
| osmFISH | stDyer Fig. 5a：stDyer 0.733、SpaDo 0.661、stDyer (KNN) 0.632、BASS 0.573、DeepST 0.561、CellCharter 0.487、GraphST 0.373。 | 4,839 与 4,939 两种细胞数记载待核，不能据此推断成员相同。 |
| STARmap | STAGATE 补图 S16：STAGATE 0.544、SpaGCN 0.484；stDyer Fig. 6a（补充记录 MPP016、MPP017）：SpaDo 0.730、stDyer 0.664。 | 不跨论文合榜；先核样本、区域标注和域数预算。 |

## 09 自研方法表现

未测。仅在有真实回执后分片报告 ARI、NMI、失效原因和完整范围的不确定性；随机簇不是模型成绩。

## 10 消融实验

拟在同一切片内比较原空间邻接与预先固定的置换邻接，保持表达、输入点集、簇数预算、后端和种子相同；按片配对报告差值。相邻切片相关，不把 12 片当作 12 位独立患者。未执行。

## 11 API 使用

见[原生接口](../../../docs/native_benchmarks.md)与[空间契约](../../../docs/contract_spatial.md)。获准后以 `lab.tasks.open('spatial_domain_dlpfc')` 选入口，`get_split()` 查范围，`load('all', unit_id=...)` 逐单位取表达和坐标，`targets=None`。预测 `units` 下每单位交 `sample_ids`、`labels`；读一片不代表只需交一片。

用 `submit_native` 封存并独立留存回执；`check_native_batch` 只核覆盖，`score_native` / `replay_native` 分别需真值权限。预检若发现串片、漏点即停。当前证据见[建设验收](#建设验收)。

## 12 已知问题

**协议准入**：`pending`。先核 DLPFC 全量键和域数声明、osmFISH 许可与计数分歧、STARmap 再上传授权链。两项小鼠来源元数据均未批准训练；三个入口都缺同协议复测。

### 建设验收

**验收日期**：未验收

| 协议 | 数据版本 | 数据 | 工程 | 文献 | 原协议复现 | 公平排名 | 证据与限制 |
|---|---|---|---|---|---|---|---|
| `T1a_spatial_domain_dlpfc_v0.1` | `null` | 待核 | 待核 | 待核 | 未评估 | 未评估 | [spatial_domain_dlpfc](../../native/protocols/T1a_spatial_domain_dlpfc_v0.1.yaml) 待核 12 片覆盖及 oracle 域数。 |
| `T1a_spatial_domain_osmfish_mouse_cortex_v0.1` | `null` | 待核 | 待核 | 待核 | 未评估 | 未评估 | [spatial_domain_osmfish](../../native/protocols/T1a_spatial_domain_osmfish_mouse_cortex_v0.1.yaml) 待核筛选与许可。 |
| `T1a_spatial_domain_starmap_mouse_visual_cortex_v0.1` | `null` | 待核 | 待核 | 待核 | 未评估 | 未评估 | [spatial_domain_starmap](../../native/protocols/T1a_spatial_domain_starmap_mouse_visual_cortex_v0.1.yaml) 待核再上传来源和解剖参考。 |

## 13 更新记录

- 候选整理：区分给定域数与自主选簇，补齐三份来源协议和分母；未签收，见[建设验收](#建设验收)。
