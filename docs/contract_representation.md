# 表示、整合与 RNA→ADT 契约

这里说明模型可见的输入和评价方独立保管的三个对象，不发放数据、训练或计分许可。数据集与协议仍用登记的原 ID。**不把 scIB Overall、UCE 增益、论文 AUROC 或校准误差当作本协议的指标。** 下例全为合成数据；可运行的完整样例见 [专项测试](../tests/test_native_representation.py) 中的 `example(entry_id)`。

| 入口 | 可见输入与划分 | 提交及范围 |
|---|---|---|
| batch_integration_lung | 转导式整合；`GSE130148_raw_counts`，只有 `all`，无折 | 每个细胞一个向量；无细胞类型监督或先验类别数 |
| frozen_embedding_wmc | 仅 `GSE193321_WMC_symbols`，无物种推断，只有 `all`，无折 | 冻结表示；不得在该集合拟合、微调或选模。预训练排除须有外部证据 |
| rna_to_adt_citeseq | 原始 RNA 计数；按来源批次留出，逐折独立 | 每个留出细胞 × 每个合格 ADT 的非负 `log1p` 计数 |
| [单细胞与表征输入资源](native_task_map.md#15-个仅输入资源) | 独立来源矩阵，只有 `all`，无折 | 仅输入；不造标签、不合并物种、参考系或不同观测类型 |
| input_single_cell_platforms | `cortex_mm10`、`mixture_hg19_mm10`、`pbmc_hg38`，不传 `split` | 仅 RNA；没有 ATAC 或配对真值，不评跨模态预测 |

## 读取：先发布脱标产品

`make_reader(dataset_id, data_root, protocol)` 只用于平台内部。`data_root` 是已获准的真实数据集目录，不是研究总根。管理方先在独立位置核验资料、固定单元、逐轴顺序与文件摘要，按用途发布只读导出。以下 `P` 表示其下的 `prepared/zplatform_v1/`。读取器不下载、不解包、不创建索引，不打开原注释表；缺产品、路径链接、身份不一致或不支持的格式会被拒绝。模型不得获得原始目录、配置、保管方对象或留出真值挂载。延迟读取不是进程隔离，必须由运行环境保持文件不可变和权限分离。

`list_units()` 给出单元摘要。`get_split(fold=None)` 给出划分。`load(split=None, *, fold=None, unit_id=None, load_expression=True)` 返回 `inputs`（以来源单元为键）、`targets`、`split`、`fold`；`load_expression=False` 只核元数据，**不能证明矩阵可读**。`test`、`all` 和默认读取的 `targets` 都是 `None`。仅明确请求并获准的 rna_to_adt_citeseq `train` 可返回监督。

### 逐单元表达产品（除 input_single_cell_platforms、rna_to_adt_citeseq）

旧索引包含绝对路径，旧单元元数据混有评价标签；**不可直接作为模型输入**。保管方另导出 `P/integration_inputs.json`，只保留以下字段。`shape` 始终是细胞或观测数 × RNA 特征数。表格单元另有 `delimiter`（`,` 或 `\t`），其余格式不填。`list_units()` 返回不含 `delimiter` 的这六个字段，`get_split()['all']` 返回全部单元名。

```json
{"schema":1,"dataset_id":"scib_GSE130148","units":[
  {"unit_id":"GSE130148_raw_counts","shape":[3,2],"format":"table","delimiter":",",
   "species":null,"reference_namespace":null,"observation_kind":"cell_or_nucleus"}
]}
```

每个 `P/inputs/<unit_id>.json` 仅含以下四个键。原表的 `cell_type`、`group`、批注、聚类、标签计数及任何路径都不进视图。保留重复基因符号和原顺序，不做同源映射。`inputs[unit_id]` 增加 `sample_ids`（同 `cell_ids`）、`shape`、`species`、`reference_namespace`、`observation_kind` 和 `expression`。

```json
{"cell_ids":["GSE130148_raw_counts::a","GSE130148_raw_counts::b","GSE130148_raw_counts::c"],
 "source_cell_ids":["a","b","c"],"gene_names":["g1","g2"],"batch_ids":["X","Y",null]}
```

`cell_ids = [unit_id + '::' + source_cell_id, ...]`；`batch_ids` 只取明确来源，未知是 `null`，不能解释为患者或供体。batch_integration_lung 以完整条码匹配原 `GEO_Sample` 和评价方的 `celltype`。frozen_embedding_wmc 必须先按已发布名单投影，只可包含 `GSM数字_AB数字` 形式的 WMC 表，`species=null`，`reference_namespace="GSE193321_WMC_symbols"`；原 WMC 键精确匹配 `seq_batch_id` 及评价方的 `group`。**正式范围另由平台对照独立冻结的 149 个单元和 57,216 个细胞 ID 核验**；名称格式、数目或这里的合成名册均不能证明覆盖。人 10x 和小鼠 multiome 不属于该任务，即便表面维度相符也不得拼入。

`expression.read_rows(rows, columns=None)` 或 `expression[rows, columns]` 按零基索引、切片或布尔掩码选区，返回 `float32` CSR，单次上限 16,000,000 个矩形位置，拒绝隐式稠密化、重号及越界。文件名从单元名推导，不接受任意路径；下表 `U` 代表 `<unit_id>`，均在数据集的 `files/` 下。

| `format` | 产品 | 读取规则 |
|---|---|---|
| `table` | `U.csv.gz` 或 `U.txt.gz` | 基因 × 细胞；可有左上表头占位；按原列和行名逐项核对 |
| `mtx` | `U.mtx.gz`、`U.features.tsv.gz`、`U.barcodes.tsv.gz` | 特征 × 细胞，坐标式 general；核对维度、非零项数与双轴，带类型时仅 `Gene Expression` |
| `10x_h5` | `U.h5` | 单基因组组；核对条码、形状与基因顺序，过滤非 RNA 特征 |
| `mat_csc` | `U.mat` | 未压缩小端 MATLAB v5，稀疏 `DGE` 细胞 × 基因；校验 `barcodes`、`genes`，只映射选中列，绝不截断补齐 |
| `h5ad` | `U.h5ad` | 已裁剪 `obs`、`var` 轴与 `X`；支持稠密、CSR 和 CSC，不猜测标签列 |

input_neural_atlas 保留原协议五个合格 MAT 单元，排除 `GSM3017260_100_CNS_nuclei`（131 行、312 条码）；`cluster_assignment` 不是细胞类型。input_rodent_spleen 保留字面 `nmr` / `mouse` / `unresolved`，input_chick_retina、input_chick_heart 保留 `chicken`；来源名含 `spatial_RNAseq` 的观测是 `spatial_spot`，不能作单细胞。

### RNA 与按折训练监督（input_single_cell_platforms、rna_to_adt_citeseq）

`P/U.json` 使用原独立元数据产品：`schema_version="1.0"`、`dataset_id`、`unit_id`、`paired`、`input_scale="raw_counts"`、`cell_ids`、`barcodes`、`batch_ids`、`feature_names`、`protein_feature_names`、`protein_feature_symbols`。rna_to_adt_citeseq 还核对 `target_scale="log1p_raw_ADT_counts"`。`cell_ids` 是 `U:原条码`；input_single_cell_platforms 的批次是原条码首个点之前的前缀，蛋白列表为空。rna_to_adt_citeseq 批次为 `U`，特征须由原 `Antibody Capture` 中提取，ID 前缀 `ADT_`、符号不含 `isotype`（忽略大小写），排除 HTO。同一来源的 RNA 与 ADT 应有相同条码和原列配对证据。不是由本读取器重建配对。

`P/U.rna.h5` 为独立的细胞 × 基因 CSR：根属性 `shape` 和一维 `data`、`indices`、`indptr`，顺序须与配套元数据共同核验、冻结。input_single_cell_platforms 从 `inputs[U]['expression']` 取 RNA；rna_to_adt_citeseq 从 `inputs[U]['modalities']['rna']` 取 `expression`、`feature_names`、`cell_ids`。`target_feature_names` 只给待预测的 ADT 名称。`load_max_cells` 仅供小样本读取演练，`load_truncated` 标记截断，不改变 `get_split()` 和计分分母。

| `fold` | `train` | `test` |
|---|---|---|
| 0（默认） | SLN208 | SLN111 |
| 1 | SLN111 | SLN208 |

折号仅接受整数 0 或 1，不把布尔值或字符串当折号。`validation` / `val` 为空，不能用测试批次调参。来源批次隔离不证明供体隔离。每折仅在该折获准的独立挂载提供 `P/training/fold_<fold>/U.protein.h5`，采用同一 CSR 规范，另含 `sample_ids`、`feature_names` 两个一维字符串数组，顺序与训练元数据一致。旧的同目录蛋白矩阵不作为回退。`targets[U]` 包含 `sample_ids`、`feature_names`、`raw_counts`、`values=log1p(raw_counts)`、`scale`。不同折不得共用可见监督挂载。

## 独立评价对象

`validate(protocol, roster, predictions)` 只核名册和预测，`score(protocol, roster, predictions, truth)` 先复核再消费真值，均不读文件。三者都是 `{"units":{"来源单元名":{...}}}`，下面每行展示一个**单元的内容**。全单位、全样本及所需特征精确覆盖，拒绝重复、缺漏、多余、错折、非有限值和附加预测字段。允许乱序，按列出的 ID 对齐，绝不凭行号配对。平台预检比原探索性子集报告更严格：不允许用提交子集替换冻结名册。报告不回传逐例键、向量或答案。

### batch_integration_lung、frozen_embedding_wmc

```python
ids = ['GSE130148_raw_counts::' + c for c in 'abcde']
roster_unit = dict(sample_ids=ids, species=None, reference_namespace=None)
prediction_unit = dict(sample_ids=ids, embedding=[[0, 1], [1, 1], [0, 0], [4, 1], [5, 1]])
truth_unit = dict(sample_ids=ids, cell_type=['A', 'A', 'A', 'B', 'B'], batch_ids=['X', 'Y', 'X', 'Y', 'X'])
```

frozen_embedding_wmc 示例改用 `GSM0000001_AB01::a` 等同单元前缀和上述 WMC 命名空间。`embedding` 为有限、同宽、非空的 N × D 数值矩阵，跨单元按 `float64` 合计最多 256 MiB。缺失标签用 `null`，细胞类型空串、`NA`、`NaN`、`None` 也按原规则视为缺失。即使标签缺失，仍须提交该细胞。

1. 将全范围 ID 按字典序排序；超过 2,000 个时，以 `linspace(0, n-1, 2000, dtype=int)` 等距取样。**然后**过滤缺失细胞类型。欧氏距离分块计算，不按单元另取上限。单例簇、零距离分母的轮廓系数为 0。
2. `cell_type_asw` = (细胞类型轮廓系数均值 + 1) / 2，要求 `1 < 类型数 < 有标签细胞数`。
3. `batch_asw_within_cell_type`：在每个类型中排除无批次者；仅当 `1 < 批次数 < 有批次细胞数` 才求 `mean(1 - abs(批次轮廓系数))`，再对合格类型等权平均。两项均越大越好，不再求综合分。
4. `counts` 列明单元、提交、范围、截断、标注及合格类型数。两项均有定义才 `complete=true`；一项缺失为 `partial`，均无定义为 `unsupported`。缺项不填零，原因记在 `skipped_metrics`。

### rna_to_adt_citeseq

```python
axes = dict(sample_ids=['SLN111:a', 'SLN111:b'], feature_names=['ADT_p', 'ADT_q'])
roster_unit = dict(**axes)
prediction_unit = dict(**axes, values=[[0., 0.7], [1.1, 0.]], scale='log1p_raw_ADT_counts')
truth_unit = dict(**axes, raw_counts=[[0, 1], [2, 0]])
```

每次只收该折的测试单元。`values` 是细胞 × ADT 非负有限矩阵，`scale` 可省略但不得更改。`raw_counts` 是同轴原始非负整数，评价方只变换一次 `log1p`。`mae` 在全部细胞 × 全部 ADT 上求平均，越小越好。`pearson_macro_feature`、`spearman_macro_feature` 在每个 ADT 内跨细胞计算，后者并列取平均秩；两项对有定义的 ADT 等权平均，越大越好。少于两细胞、实测或预测恒定时该列的相关性均无定义，不影响 MAE 分母；无合格列则相关项为 `null`。`counts` 分列细胞数、特征数及相关性有定义/无定义列数。任一列无定义即 `complete=false`，不跨折平均。完成标志不表示协议批准、原文复现或排名资格。
