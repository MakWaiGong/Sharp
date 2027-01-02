# 单细胞类型注释：输入裁剪和独立评价

`cell_type_annotation` 预测留出供体每个输入细胞的类型。下列三个范围各自独立，沿用来源比较协议，不代表论文同折、许可批准或排名资格。

| 入口 | 数据集 / 原协议 ID | 读端划分 | 完整评价名册 |
|---|---|---|---|
| cell_type_baron | `baron_GSE84133` / `T1e_cell_type_annotation_baron_v0.2` | 显式整数折 1–4；每折 2/1/1 供体 | `fold=None`，四折折外预测各一次；`human1` 至 `human4` 分别属于测试折 1 至 4 |
| cell_type_xin | `xin_GSE81608` / `T1e_cell_type_annotation_xin_v1` | `None` 或整数 1；12/3/3 供体 | `Non T2D 11`、`Non T2D 12`、`T2D 6` |
| cell_type_segerstolpe | `segerstolpe_E-MTAB-5061` / `T1e_cell_type_annotation_segerstolpe_v1` | `None` 或整数 1；6/2/2 供体 | `H6`、`T2D4` |

供体名保留大小写和内部空格。`get_split(fold=...)` 返回 `train`、`validation`、`test` 的冻结供体列表；`list_units()` 只列协议声明的单位，不证明物理文件就绪。Baron v0.1 没有这里要求的独立验证供体，不能代替 v0.2。每个 Baron 折单独授权、单独进程、单独根目录；不同折不共享标签、缓存、训练状态或选模结果。全折评价权限不自动授予任一折的输入权限。

## 模型视图

```python
task = lab.tasks.open('cell_type_baron')          # 仅限已被明确授权的用途
split = task.get_split(fold=1)
batch = task.load('test', fold=1, unit_id=split['test'][0], load_expression=False)
assert batch['targets'] is None
```

`load(split, *, fold=None, unit_id=None, load_expression=True)` 只收 `train`、`validation`（也可写 `val`）和 `test`；不支持 `all`。Baron 不能省略阶段或折，另两项默认测试阶段和第 1 折。指定供体必须属于该折该阶段，否则拒绝。未指定供体即加载该阶段全部供体。返回 `inputs`、`targets`、`split`、`fold`：

- `inputs[donor]` 仅有 `unit_id`、`cell_ids`、`gene_names`、`expression`、`source_scale`、`reference_labels_included=False`。矩阵为细胞 × 基因 `float32` CSR，行列依次对应这两个 ID 列表；`load_expression=False` 只略过矩阵文件，不替代矩阵验收。按原名字、命名空间与顺序核对，不按位置猜测跨来源对应关系。
- 训练、验证的 `targets[donor]` 为独立的 `{cell_id: 作者类别字符串}`，仅分别用于本折拟合、选模。`test` 的 `targets` 恒为 `None`，读端没有提取测试答案的入口。方法只接收获准内容，不持有授权根、原数据、协议配置、评价文件或读取器对象。

## 保管方预裁剪契约（不在读端执行）

旧 Baron 归档把 `assigned_cluster` 放在表达同一行；另两套旧元数据含 `label_counts` 及来源路径。不能在读端打开后再删除字段，也不能直接复用含其他折答案的目录。须由独立获准的保管方在隔离环境先生成分折、分阶段的最小视图。没有视图、审批、冻结成员或原始顺序证据时停止，不自动下载或回退到原件。

1. **Baron**：限定 GSE84133 的四个人类供体，按原表首列细胞 ID 和第 4 列起的 20,125 个基因原序取非负整数 UMI，剥离条码和第三列标签。按键另存监督和评价答案，禁止由标签构造输入。四供体细胞数依次为 1,937、1,724、3,605、1,303，总数 8,569。不得用标签分布选择细胞。
2. **Xin**：使用全部 1,600 个 GEO 细胞而非论文 1,492 子集。按 SOFT 明示的标题编号对应 `Sample_N`，供体和类型来自 `donor id` 和 `cell subtype`；基因用数字 `gene.id` 字符串，不换成符号。**Segerstolpe**：按 SDRF `Source Name` 一一关联，供体用 `individual`；保留 `single cell quality == OK` 且 `inferred cell type != not applicable` 的细胞，保留 `unclassified` 和共表达类别。原 3,514 是筛选前上限，不是评价分母。按 IDF 只取前 3,514 个数值列的 RPKM，不拼接后一组计数，排除 `ERCC` 前缀和 `eGFP`。两者均排除重名基因的**所有**出现，按来源原序保留 `float32` RPKM，不取对数、不重建计数、不额外归一化。若已有经核验的 `prepared/zplatform_v1`，可原字节复制下述获准文件；不可复制旧元数据或测试监督文件。
3. **冻结并分发**：在保管端双向核对原始来源、标签关联、纳排、折角色、细胞与特征顺序、数值、矩阵维度和摘要；Xin/Segerstolpe 细胞 ID 在来源内全局唯一，Baron 使用 `(donor, cell_id)`。跨全部角色检查供体/同源细胞隔离。将各次读取授权到同一折的指定阶段，分开挂载。独立保管测试名册与答案，另留视图清单的可信摘要；文件内散列只能发现相对清单的变化，不能自行认证清单。不同角色不可共享完整原包。

每个授权数据集根下固定 `prepared/annotation_v1/<train|validation|test>/`。各阶段独立，文件均为实际普通文件，不接受软链接、硬链接或清单指定的任意路径。`XX` 按 **全部供体名称字典序排序、从 00 起** 两位编号，不因筛选阶段或供体而重编。JSON 为 UTF-8，无重复字段。

| 文件 | 精确内容 |
|---|---|
| `view.json` | `schema` 为整数 1；`dataset_id`、`protocol_id`、整数 `fold`、`split`、`source_scale`（Baron 为 `raw_umi_counts`，另两项为 `RPKM`）、`n_genes`、`genes_sha256`、`cell_counts`（全部供体名映射到正整数细胞数）、`units`（仅当前阶段全部供体名映射到下述摘要对象） |
| `genes.json` | 唯一、非空的基因名字符串列表，三阶段及各折同序 |
| `unit_XX.inputs.json` | 仅 `{"cell_ids":["demo1","demo2"]}` 形式，唯一、非空、与矩阵行同序 |
| `unit_XX.npz` | `scipy.sparse.save_npz` 写出的规范 `csr_matrix`，有限非负 `float32`；单文件不超过 256 MiB |
| `unit_XX.targets.json` | 仅训练或验证：与输入全覆盖的细胞到类别对象，按键对齐；禁止在测试目录放置 |

每个 `units[donor]` 只有 `inputs_sha256`、`matrix_sha256`，训练和验证另须 `targets_sha256`；均为对应文件原始字节 SHA-256 的 64 位小写十六进制。测试清单连目标摘要也不接受。除读取请求指定的阶段、供体外，不打开其余监督文件。完整合成文件写法见[测试中的 `_export`](../tests/test_native_annotation.py)。它不处理真实数据、也不是授权或生产导出工具。

## 提交与评价端字段

`validate(protocol, roster, predictions)` 仅核对冻结测试名册与提交。`score(protocol, roster, predictions, truth)` 先重新预检，再按供体和细胞键计算；两者都不读文件。以下是 **cell_type_segerstolpe 合成示例**，三个字典分开保管和传递，真值不进入提交：

```python
roster = {'units': {
    'H6':   {'fold': 1, 'sample_ids': ['c1', 'c2']},
    'T2D4': {'fold': 1, 'sample_ids': ['c3', 'c4', 'c5']}}}
predictions = {'units': {
    'H6':   {'fold': 1, 'sample_ids': ['c2', 'c1'], 'labels': ['novel', 'alpha']},
    'T2D4': {'fold': 1, 'sample_ids': ['c3', 'c4', 'c5'], 'labels': ['beta', 'beta', 'beta']}}}
truth = {'units': {
    'H6':   {'fold': 1, 'sample_ids': ['c1', 'c2'], 'labels': ['alpha', 'alpha']},
    'T2D4': {'fold': 1, 'sample_ids': ['c4', 'c5', 'c3'], 'labels': ['beta', 'beta', 'beta']}}}
```

- `sample_ids` 是有序非空 `cell_ids` 字符串列表，`labels` 与本对象的 ID 等长同序。三者可独立乱序，但供体、折、每供体的细胞集合必须完全相同。单位内 `fold` 始终用整数，不能用 `true` 或字符串。外层 `protocol.fold` 为 `None` 或合法整数；Baron 指定单折时只能传入该折测试供体。具体样例由[测试模块](../tests/test_native_annotation.py)的 `example('cell_type_baron')`、`example('cell_type_xin')` 和 `example('cell_type_segerstolpe')` 生成，均对应 `protocol.fold=None`。
- 原预测映射需无损转换为上述有键列表，不得直接按行拼接、静默去重或附加真值字段。类别不做字符串转换或跨研究协调。预测沿用有限数字或非空类别字符串，数字不是类别索引，布尔值、空白及 `NaN`、`Inf`、`None`、`null` 等占位无效。真值用原类别字符串；仅 Baron 可用显式 `null` 表示来源无标注，仍须预测并计入未标注数，不能省略该行。不得按预测结果删减名册。真实 Baron 规格为全部有标注，异常缺标须先由保管方核实。
- **拒收边界**：任何错折、缺漏、重复、非法类型、额外字段、非法标签或无可评参考供体均抛 `ValueError`。来源实现可在个别供体失败后给成功子集诊断均值；当前整批入口在预检即拦截失败提交，不开真值、不返回子集诊断，不将其当成完整结果。预测前须独立冻结实际测试名册并核对批准的完整导出；仅凭供体数、上限或合成样例不能认证实际人群。
- **计量**：每供体在有参考标签的细胞上算 accuracy 和参考、预测类别并集的 macro-F1（每类 `2TP/(2TP+FP+FN)`，无命中贡献 0）。再按供体等权给 `mean_accuracy`、`median_accuracy`、`mean_macro_f1`、`median_macro_f1`，均越高越好，不按细胞总数加权。上例供体等权平均 accuracy 为 0.75，不是合并细胞的 0.8。返回 `metrics`、`counts`、按协议顺序且不带逐例标识的 `per_donor`、`complete`、`completion_scope`、`fold_complete`。Baron 单折仅 `fold_only`，即使全预测正确也 `complete=False`。小组统计仍留在授权评价环境。完成覆盖不证明真实运行、盲测或排名资格。
