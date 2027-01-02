# 空间域识别：逐切片 / 单标本契约

给定一片或一个标本的原尺度表达和二维坐标，为**每个输入位置**提交簇标识。独立评价端按输入 ID 对齐解剖参考，在各单元内部计算 ARI 和算术归一化 NMI。三项都是转导式无监督任务，不检验跨患者、跨片或跨标本泛化。协议仍待批准；以下是工程契约，不授予读数、训练、计分或排名资格。

| 入口和来源协议 | 单元与输入范围 | 簇数信息 |
|---|---|---|
| `spatial_domain_dlpfc` · `T1a_spatial_domain_dlpfc_v0.1` | DLPFC：151507–151510、151669–151676，逐片，12 片均须提交。协议载明 47,681 个输入 spot，47,329 个有层标注，352 个未标注。 | `oracle_k`：151669–151672 为 5，其余为 7。由公开协议给出，不能从答案求值。 |
| `spatial_domain_osmfish` · `T1a_spatial_domain_osmfish_mouse_cortex_v0.1` | `SScortex`；仅源 `Valid == 1`，协议载明 4,839 个细胞、33 个基因。 | 不提供 k，不可用区域标签选簇数。 |
| `spatial_domain_starmap` · `T1a_spatial_domain_starmap_mouse_visual_cortex_v0.1` | `STARmap_20180505_BY3_1k`；全部源细胞，协议载明 1,207 个细胞、1,020 个基因。 | 同上。 |

正式范围须在入库时独立核对来源版本、逐单元身份、顺序、计数、坐标和表达摘要。上述公开总数不是成员清单；库函数按外部冻结名册核全覆盖，报告实际分母，不用总数猜测成员或填补缺失。DLPFC 的 k 是方法可用信息，不是“预测必须恰有 k 个非空簇”的新验收规则。

## 模型侧

`get_split()` 声明 `applicable=False`、`split='all'`，无训练、验证、测试或折。`list_units()` 仅列协议单元，不证明文件可用。`load()` 只接受 `split=None` 或 `'all'`、`fold=None`；DLPFC 必传一个字符串 `unit_id`，两个单标本可省略。示例（需独立授权的任务对象）：

```python
task = lab.tasks.open('spatial_domain_dlpfc')
view = task.load('all', unit_id='151507', load_expression=False)
unit = view['inputs']['151507']
assert view['targets'] is None and unit['oracle_k'] == 7
assert unit['expression'] is None  # 只读轴、坐标及结构，不读表达值
```

`inputs[unit_id]` 下，`sample_ids` 是有序行键（兼容别名 `cell_ids`、`barcodes`），`feature_names` 为有序列键或来源名称。`shape=[行数,列数]`，`coordinates` 为对应行的二维数组；`expression` 默认加载，行是输入位置，列是基因，不归一化、不拼片、不换算长度。DLPFC 用 CSR，另给 `gene_ids`、`gene_symbols`、`coordinate_metadata`、`coordinate_columns=['pixel_col','pixel_row']`。两小鼠标本用稠密矩阵，`gene_names` 保留来源名称。名称不自动去重或当作稳定 ID。结果不含文件路径、答案、标签可用掩码或评测码表。

### 授权根下的文件契约

根指向一个已授权的数据集目录。输入文件必须为独立普通文件，不能是软链、硬链别名、HDF5 外部/虚拟存储。不得把含答案的目录、配置或管理对象直接交给方法进程；挂载和摘要由保管方独立约束。

- **DLPFC**：读取 `files/h5/<unit_id>_filtered_feature_bc_matrix.h5` 的 10x `matrix/{barcodes,shape,data,indices,indptr,features/id}`，`features/name` 缺失时以 ID 显示。原始 CSC 为基因 × spot。`files/10x/<unit_id>/tissue_positions_list.txt` 为无表头 CSV：barcode、in_tissue、array_row、array_col、pixel_row、pixel_col；按条码匹配，允许原位置表另有非输入行。以 H5 条码为准，既不再次按 in_tissue 过滤，也不打开层标注表。
- **osmFISH、STARmap**：源 loom 和 ZIP 中的 H5AD 混有答案。仅接收保管方事先另行授权、独立新建的 `prepared/spatial_inputs_v1/<unit_id>.h5`。不是把原件改名或删除几个键；从空文件逐数组复制以下白名单，保留原始值、顺序、数值类型和轴，字符串为 UTF-8，不复制属性、隐藏数据集、链接或原始容器字节。缺导出或发现额外字段即拒绝，不回退读取混装原件。未在本工程执行真实导出。

| 投影 | 唯一允许的 HDF5 数据集 | 读取方式 |
|---|---|---|
| `SScortex.h5` | `matrix`、`row_attrs/Gene`、`col_attrs/CellID`、`col_attrs/Valid`、`col_attrs/X`、`col_attrs/Y` | 对应 `osmFISH_SScortex_mouse_all_cells.loom` 的同名数组。保留全部源列和 0/1 标志；读取器按 `Valid==1` 同步选 ID、X、Y 和矩阵列，再转置为细胞 × 基因。 |
| `STARmap_20180505_BY3_1k.h5` | `X`、`obs/_index`、`var/_index`、`obsm/spatial` | 仅来自 `STARmap_Mouse_Visual_Cortex.zip` 内 `14.STARmap_mouse_visual_cortex/STARmap_20180505_BY3_1k.h5ad`；`X` 为细胞 × 基因，空间轴按原顺序。 |

## 评价侧：三个独立 JSON 对象

`roster`、`predictions`、`truth` 的唯一顶层键是 `units`，其下使用上表完整单元名。每个名册单元仅 `sample_ids`，预测与答案每单元仅 `sample_ids` 和等长的 `labels`。ID 为非空字符串，**以单元和 ID 联合对齐**，同一单元内不得重复，三个对象可各自乱序。示例是缩小的合成 `spatial_domain_osmfish`，三行分别来自不同保管边界，不是同一个提交文件：

```json
{"units":{"SScortex":{"sample_ids":["a","b","c"]}}}
```

```json
{"units":{"SScortex":{"sample_ids":["c","a","b"],"labels":[1,0,0]}}}
```

```json
{"units":{"SScortex":{"sample_ids":["b","c","a"],"labels":["Layer 4","Layer 6","Layer 4"]}}}
```

- 预测是簇标识，允许有限数值或非空字符串，拒绝布尔值、空值、空白和 `NaN`、`None`、`null`、带或不带符号的 `Inf`/`Infinity` 等占位词（不区分大小写）。不提交真值、指标、坐标或其他附加列。
- DLPFC 答案仅 `L1`–`L6`、`WM`，或用 JSON `null` **显式**标记无层标注的位置；例如 `{"sample_ids":["b1","b2"],"labels":["L3",null]}`。两者都要预测；仅后者不进入指标。不能通过缺 ID 表示未标注。两小鼠标本不接受空答案。osmFISH 只能取 `Valid==1` 的解剖 `Region`，不能用 `ClusterID`/`ClusterName`；STARmap 只能取 `obs/label` 按 `obs/__categories/label` 解码后的解剖名称，须先核验整数编码、长度和取值范围，不能用另附的细胞类型注释。答案的提取、封存与授权均属独立保管方职责。
- `validate` 只核协议、冻结名册和预测。缺失、重复、多余、非法值或未知单元均在打开答案前拒收。`score` 先走同一校验，后按键比对答案，再逐单元计算 Hubert–Arabie ARI 和 `2I/(H1+H2)`（自然对数）；单元等权，均值和中位数分开报 `mean_ari`、`median_ari`、`mean_nmi`、`median_nmi`，均越高越好。不把所有切片混成一个分区。`counts` 给出输入、忽略、实评和有效/失败单元数，`per_unit` 只给公开单元的汇总、状态和失败原因。
- `complete` 只表示冻结范围内所有单元可评，不代表正式准入或论文复现。与来源的区别是平台对坏提交严格拒收；仅离线合成回归函数 `diagnose_synthetic` 保留原来的缺片、缺点、重复、多余或非法预测导致整片失败的计算路径，不接入提交或正式计分。无可评标注也是整片失败。失败片指标为 `null`；部分失败为 `partial_failed_slices`，只对有效片作诊断汇总；全部失败为 `failed_all_slices`，四个指标均 `null`，不补零。

[合成测试与完整示例](../tests/test_native_spatial.py) 中 `example(entry_id)` 生成三份独立对象。合成分母与协议总数相同不等于核验过真实身份、真实导出或方法表现。
