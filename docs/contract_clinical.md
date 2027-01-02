# 临床输入与独立评价契约

本页约定平台已批准视图的形状和评价方持有的 JSON 字段，**不授予数据、训练或评分权限**。临床模块不下载、不执行来源脚本、不训练、不重新分组。下列范围对应当前默认协议；不以替代协议或其他研究的病例补足缺口。示例是合成数据，不代表真实结果。

## 1. 先选终点与评价键

| 入口 | 输入、划分与计分对象 | 预测字段 | 真值字段（独立评价方） |
|---|---|---|---|
| drfs_breast_neoadjuvant | GSE25065 队列内患者留出，`z_holdout` 单元，DRFS，年；不是原论文整组外部验证或病理响应 | `risk` | `time`, `event` |
| pfs_nsclc_immunotherapy | GSE135222 患者留出，PFS，保留原时间单位；不推断六个月 DCB | `risk` | `time`, `event` |
| response_nsclc_immunotherapy、response_melanoma_prcr、response_melanoma_hugo、response_urothelial_compass | 各队列按冻结患者分组留出，提交原 `sample_ids`；response_melanoma_hugo 同人不同标本不能跨折，不把表达行数当作独立患者数 | `probabilities` | `label` |
| response_melanoma_pre | GSE115821 全部 7 名严格 PRE 患者外测；将 11 份 PRE 样本按患者分组，每组逐列取原计数算术均值，每名患者等权 | `scores` 或 `probabilities` | 11 份来源样本的 `label`，同人须一致 |
| response_melanoma_tcells | GSE120575 严格 PRE 患者均值与细胞袋，19 名患者沿用 11/4/4 划分；4 个测试键为 `Pre_Px`，不能提交细胞键、病灶投票或治疗后参考 | `probabilities` | `label` |
| response_deeppt | 作者 DeepPT **预测表达 → 响应**，八个药物／癌种／队列单元分别外测，不评图像到表达 | 单元内二选一：`scores` 或 `probabilities` | `label` |

除 drfs_breast_neoadjuvant、response_deeppt 外，评分单元名是 `cohort`。response_deeppt 必须一次提交下列全部单元，键仅在单元内匹配：`ALKi_Alectinib` 8、`ALKi_Crizotinib` 6、`PARPi` 13、`Trastuzumab_1` 64、`Trastuzumab_2` 85、`Bintrafusp_cesc` 16、`Bintrafusp_hnsc` 33、`Bintrafusp_lung` 9。合计 234 个单元内样本，不表示 234 名跨单元独立患者。输入是已按精确重复患者列取均值的发布产品，不重新合并相似键、换算量纲或臆定对数底；不向方法传递作者 EMS 预测。若保管方另获准重评 EMS，按相同八单元 `scores` 提交并单独标记作者来源，不能据此声称复跑过模型。

响应高值表示更可能响应。二值 `label` 的含义保留原协议：NSCLC 免疫治疗响应与黑色素瘤 T 细胞队列的响应者为 1；黑色素瘤 PRCR 队列的 PRCR 为 1，SD/PD 为 0，UNK 排除；黑色素瘤 PRE 外测的 R 为 1；Hugo 和 COMPASS 的完全或部分响应为 1，Hugo 的疾病进展为 0，COMPASS 的 SD/PD 为 0、缺失排除。DeepPT 沿用作者二值定义。纳排和映射由保管方在冻结前核定，不在评价时临时筛选。外测不能拟合特征选择、变换、阈值或选模。

## 2. 任务输入

使用 `lab.tasks.open('response_melanoma_pre')` 返回的获准任务对象。`list_units()` 给 `unit_id`；`get_split(fold=None)` 给冻结成员或 `applicable=false`。九个计分入口只有一个固定分区，`fold` 接受 `None`、整数 `0` 或字符串 `'0'`。`load(split=None, *, fold=None, unit_id=None, load_expression=True)` 返回 `dataset_id`、`fold`、实际 `split`、`inputs` 和 `targets`。患者留出默认 `train`，`val` 是 `validation` 的别名；黑色素瘤 PRE 外测和 DeepPT 默认 `test`，训练和验证皆空。`load('all')` 是**所有输入行**，不是新分区；冻结划分中按原始 `split` 字段列出的 `all` 名单可能为空。`test`、`all`、外测和纯输入的 `targets` 一律为 `None`。

`inputs[unit_id]` 含 `sample_ids`、`patient_ids`、`timepoints`、`feature_names`、`feature_identifier_namespace`、`expression_scale`、`shape`、`expression` 等字段。矩阵为样本 × 特征，`load_expression=False` 时矩阵为 `None`。保持源顺序和尺度，按 `exclude_all_duplicate_occurrences_and_full_date_like_labels_v1` 去掉每个重名的**所有**出现、空名和完整日期形名字，不改写探针号、数字标签或版本号。黑色素瘤 PRE 外测另有 `source_sample_ids`；黑色素瘤 T 细胞队列另有 `cell_bags[patient_id]`，每袋给 `cell_ids`、`gene_names`、`shape`、`timepoint`、`expression_scale`、`expression`。正式协议 5,928 × 55,737 的细胞表达分袋以只读 float64 内存映射交付，不生成全量稠密副本；打开数值前按块核对所选袋文件摘要。不要把 `reader`、清单、根路径或授权配置交给方法进程。

### 纯输入资源：不定义评价

以下入口 `fold=None`，仅支持 `split=None` 或 `'all'`，无结果标签、无训练测试划分；拒收评分。TONIC 和 NSCLC 空间段 的数值访问必须指定一个 `unit_id`。选单元先用 `list_units()`，全量元数据不等于小开销。

| 入口 | 可读内容 | 边界 |
|---|---|---|
| input_tonic_imaging | TONIC 的单 FOV 原始派生特征或 `cells::<FOV>` 的 H5AD 细胞特征、分割标识、分群、原始坐标 | 每次最多 20,000 细胞；保留缺失值、轴序和未知物理单位。分割标签不是临床真值，标记／阳性特征不是 RNA。仅返回允许的元数据列。 |
| input_nsclc_geomx | 有患者分组的 GSE221733 GeoMx ROI 未合并探针矩阵 | 不读取原临床注释，不把 ROI 当独立患者，不生成临床响应。 |
| input_nsclc_spatial | GSE271689 每个 DCC 段实际列出的 `feature_ids`、整数计数与 `segment_id` | 不跨段补零、不丢低计数段，不推定基因、患者关联、空间坐标或终点。此视图没有 `patient_ids`、`timepoints`。 |

### 保管方导出与不兼容项

所有路径相对于独立获准、已核验、只读的数据集目录。九项及 NSCLC GeoMx ROI 的表达产品为 `prepared/zplatform_v1/clinical_manifest.json`；乳腺 DRFS 必须使用同目录 `clinical_manifest_z_holdout.json`，DeepPT 必须使用 `clinical_manifest_predicted_response.json` 且 `variant=predicted_expression_response`。单元记录指向数值 NPY、特征 JSON、可核对源摘要及索引的选择文件和窄表 `*observations.csv` 或 `*obs.csv`；表头仅 `sample_id,patient_id,timepoint,split`。黑色素瘤 PRE 外测的来源时点必须精确为 `PRE Immune Checkpoint Blockade Therapy`，旧工作划分不能提供训练标签。NSCLC 免疫治疗响应、黑色素瘤 PRCR、T 细胞及 Hugo 队列 只接收明确治疗前时点。黑色素瘤 T 细胞队列还要 `prepared/cellbags_v1/cellbags_manifest.json`，核对患者、细胞不相交、基因顺序、临床输入与袋文件摘要。名册、源文件摘要与真实分组的独立认证由受控发布流程完成，**大小吻合不能代替成员核验**。

训练和验证若原来混装，须由保管方在模型进程之外**分开导出** `prepared/clinical_supervision_v1/<entry_id>/<unit_id>/train.csv` 和 `validation.csv`，各仅含该角色的完整、无重复 `sample_id,label` 或 `sample_id,time,event`。读取按键重排，返回 `targets[unit_id]` 的 `sample_ids` 与相应目标数组。原混装 `training_targets`、留出 `evaluation_targets`、作者预测文件都不是此读取器的标签来源。缺件、混入其他角色、标签列进入观察表、旧文件名或清单不兼容即拒收，不回退到原临床表。由保管方另核患者一致性和独立真值来源，尤其是黑色素瘤 T 细胞队列 不可用病灶多数票代替患者标签。

TONIC 和 NSCLC 空间段 用 `prepared/input_access_v1/manifest.json`。TONIC 需同时提供单 FOV NPZ、特征字典和按连续 FOV 建索引的 `adata_processed.h5ad`；NSCLC 空间段按段读压缩 DCC，解压上限 8 MiB。单段或单 FOV 文件及特征字典上限 128 MiB。H5AD 由保管方发布时全量核验，运行时复核大小、修改时间、结构、单元范围、坐标与键；变更后需重验并重新发布。禁止外链、虚拟或外置 HDF5 存储。读取器不处理来源归档，不核发授权；训练／评价账号、挂载、真实原件、许可及独立摘要另审。

## 3. 评价方 JSON 契约

名册、预测和真值分别是独立对象，顶层只有 `units`，下级键为完整的单元集合。每个单元的 `sample_ids` 是非空、唯一的字符串数组；对应字段均为同长度一维有限数值数组，不能用布尔值、字符串、空值或整数绝对值大于 2⁵³ 的值。预测和真值可乱序，按键精确对齐。不得在预测中加额外列、自报成绩、删掉失败行或手填阈值。名册只保留对齐所需的身份，不能含标签。

以下为 response_nsclc_immunotherapy **合成**示例，三个字典分别保管；并非把真值传给模型：

```python
roster = {'units': {'cohort': {'sample_ids': ['a', 'b', 'c', 'd']}}}
predictions = {'units': {'cohort': {'sample_ids': ['d', 'b', 'a', 'c'],
                                    'probabilities': [0.9, 0.5, 0.1, 0.5]}}}
truth = {'units': {'cohort': {'sample_ids': ['c', 'a', 'd', 'b'], 'label': [0, 0, 1, 1]}}}
```

生存示例（drfs_breast_neoadjuvant 单元内三个对象的内容；pfs_nsclc_immunotherapy 单元名改为 `cohort`）：

```python
roster_unit = {'sample_ids': ['a', 'b', 'c']}
prediction_unit = {'sample_ids': ['b', 'c', 'a'], 'risk': [1.0, -1.0, 3.0]}
truth_unit = {'sample_ids': ['c', 'a', 'b'], 'time': [4.0, 1.0, 2.5], 'event': [0, 1, 1]}
```

黑色素瘤 PRE 外测独有的名册字段 `source_sample_ids` 是患者到来源样本的非空列表映射。预测键为患者，真值键为来源样本。下例给出完整形状：

```python
patients = [f'demo{i}' for i in range(7)]
mapping = {p: [p + '_a', p + '_b'] if i < 4 else [p + '_a'] for i, p in enumerate(patients)}
roster_unit = {'sample_ids': patients, 'source_sample_ids': mapping}
prediction_unit = {'sample_ids': patients, 'scores': [2.0, 1.0, -0.5, 0.0, 0.6, 0.7, -2.0]}
truth_unit = {'sample_ids': [s for p in patients for s in mapping[p]], 'label': [1] * 4 + [0] * 7}
```

评价端以冻结名册先对**整批**调用 `validate(protocol, roster, predictions)`，通过后才可在授权环境打开独立真值。纯函数 `score(protocol, roster, predictions, truth)` 重新校验，按单元输出 `per_unit`、`metrics`、`counts`、`complete`、`status`，不返回逐例标识、预测或标签。黑色素瘤 PRE 外测同人来源标签冲突即拒收；不去重投票。单元内指标均越高越好：

- `roc_auc` 按正负对比较，并列算一半；`average_precision` 是同分成组的召回增量乘精确率之和，**不是**梯形 PR 曲线面积。单类时两者均为 `null`。`probabilities` 须在 `[0,1]`，另报 `accuracy`，`>=0.5` 为阳性；`scores` 绝不套概率阈值。
- `c_index` 只统计较早时间为观察事件的严格异时对，`time>=0`，`event=1` 为事件，`0` 为删失。风险越高预期越早发生，并列风险算一半。报告 `comparable_pairs`，无可比对为 `null`。
- 任一应报指标无定义时，`complete=false`、`status=computed_with_undefined_metrics`；错误输入直接拒收。单单元 `metrics` 用指标名；DeepPT 只用 `单元/指标名`，没有跨药物或癌种的总分。`counts.samples` 是各单元提交数之和，不跨单元去重。

完整合成对象见[专项测试](../tests/test_native_clinical.py)的 `example(entry_id)`；三项仅输入资源只给空对象作拒收检查。运行 `python -B -m unittest discover -s tests -p test_native_clinical.py -v`。这些测试不接触真实私测数据，不证明临床有效性、无跨研究重叠、原模型复现或排名资格。
