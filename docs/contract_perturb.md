# 非配对分布预测：数据与评价约定

`perturbation_distribution_prediction` 用已冻结的对照群体和指定条件，评价提交的**分布**与独立目标群体之间的差异。预测行借用源细胞键核对覆盖，不是源、目标逐细胞配对。协议准入、真实数据许可、论文复现和排名均须另审；合成测试不构成上述证据。

| 入口、数据集 | 协议、单元 | 折与数值尺度 |
|---|---|---|
| perturbation_kang · `cellot_GSE96583` | `T2_cellot_GSE96583_v1` · `kang/stim` | 默认 `ood:101`，也接受 `iid:<patient>` / `ood:<patient>`，仅限冻结轴中 8 个样本。作者归档的有符号缩放 HVG 值，原样保留。 |
| perturbation_gbm · `cellot_GSE148842` | `T2_cellot_GSE148842_v1` · `gbm/panobinostat` | 默认 `ood:PW034`，另可 `iid:PW034`。已制备的 `log1p(10000 × count / cell_total)`、训练方差选择的 1000 列。不得更换留出者或重新选特征。 |
| perturbation_sciplex · `cellot_ethz_609681` | `T2_cellot_ethz_sciplex3_v1` · 协议 `unit_allowlist` 的全部 9 个 `sciplex3/…` 单元 | 仅 `iid`（默认，整数 `0` 亦归一至 `iid`）。保留归档 HVG 值。拒绝 4i、合并协议、改变清单及按成绩选单元。 |

源归档中 HVG 的训练专属来源并未全部核明；perturbation_gbm 是独立冻结的 GEO 衍生输入，不代表作者的细胞筛选。不得混合折、实验和数值空间比较。

## 读取者

由平台把单独授权的数据集目录和对应协议交给 `make_reader(dataset_id, data_root, protocol)`。协议含 `entry_id`、`task_key`；保留原协议 ID、折、实验、指标、单位和相对产品名。`list_units()` 报单元、条件、全轴计数及量纲，**只确认元数据**。`get_split(fold=None)` 返回标准折和各单元 `train / validation / test / ignored` 的 `source_sample_ids`、`target_count`；只在训练和验证列出 `target_sample_ids`。测试目标 ID 不由模型端拼造。读取时 `fold=None` 用上表默认值；患者折还兼容 `{"mode":"ood","holdout":"101"}`。

`load(split=None, *, fold=None, unit_id=None, load_expression=True)` 默认训练；`val / valid / eval` 归入 `validation`。不定义 `all` 或 `ignored` 的模型视图。`unit_id` 选择一个已列单元；省略则返回全范围。返回 `split, fold, paired=false, inputs, targets` 及协议与尺度说明。`inputs[unit_id]` 含 `sample_ids, feature_names, expression, shape, input_scale, context`；`cell_ids / gene_names` 是同轴别名，患者折另含许可的 `patient_ids`。`context` 只含源和目标条件名。矩阵是 `float32` 的细胞 × 特征，保留原值，不拟合。`load_expression=False` 只读元数据，矩阵为 `None`。训练和验证的 `targets[unit_id]` 为同格式的独立监督群体，无 `context`；测试 `targets=None`，不打开目标矩阵。

### 必需的物理隔离导出

旧 H5AD 的 `X` 混有留出值，CSR 连片还可能扫过邻行。本接口**不打开旧混装文件**，不接收用户指定的任意文件名，也不从混装文件临时生成视图。缺以下导出即停止相应操作；由获准保管方在外部提供冻结、核验并按折与用途隔离挂载的副本。禁止让方法直接访问保管目录、其他折或计分名册。文件名和代码检查本身不是权限隔离。

以 `data_root/prepared/zplatform_v1/` 下原协议 `cellot.experiments.<family>.path` 去掉 `.h5ad` 的相对前缀 `P` 为准：

1. `P.axes.h5ad` 仅有 `obs` 和 `var`，不含 `X`。保留原物理行顺序、原索引、协议的条件列及可选患者列，`var` 保留全特征原顺序。支持普通列和新旧 categorical；原条形码可重复，限定键为 `family:从0开始的原物理行号:原条形码`。perturbation_sciplex 同时核对协议的 `datasets/scrna-sciplex3/drugs.txt`，只对允许的 9 项分配单元。
2. `P.views/<折名中的冒号换成下划线>/<train|validation|test>/<条件名>.h5ad` 仅有 `obs, var, X`。每件只含该折、阶段和条件的许可行；`obs` 索引为上述限定键，`var` 索引为完整特征键，顺序必须逐项匹配。训练、验证源和目标分别导出；测试**只放源**。例如 perturbation_kang 默认测试源为 `datasets/scrna-lupuspatients/kang-hvg.views/ood_101/test/ctrl.h5ad`。同折共用的 sci-Plex3 对照来源相同。
3. `X` 支持稠密或 CSR，分别按 256、2048 个物理行分块。单矩阵上限 512 MiB、一次返回表达总量上限 1 GiB；超限应按单元读。缺件、外链、错轴、错折、错误 CSR 或非有限值拒收，不能退回原始文件、未测填零或重抽成员。

划分沿用每次重置 `RandomState(0)` 的排列。perturbation_kang 先逐条件取上取整 20% 作验证；perturbation_gbm 先逐样本 × 条件取 500 作验证。随后两者把指定留出者的两种条件合在一起重排，上取整 50% 为共同测试，余下部分在 `iid` 归训练、`ood` 归忽略。perturbation_sciplex 在每个条件中先取 1000 验证，再从余部取 1000 测试，其余训练。最后按原物理行号升序取各组。

## 预检与独立计分

纯字典函数 `validate(protocol, roster, predictions)` 不打开文件或真值；`score(protocol, roster, predictions, truth)` 先做同一预检。平台另行绑定授权、版本、`protocol.fold`、冻结名册与回执。名册由评价保管方独立确定，不从提交倒推。三个文档的唯一顶层键为 `units`，单元集合必须与本次完整冻结协议一致；不接受缺单元的旧式局部提交。

| 单元记录 | 必需且仅允许的字段 |
|---|---|
| `roster.units[unit_id]` | `fold` 为标准折名；`sample_ids` 为全部测试源限定键；`target_sample_ids` 为全部独立测试目标限定键；`feature_names` 为完整特征键。该记录不交给方法。 |
| `predictions.units[unit_id]` | `sample_ids` 精确覆盖测试源，`feature_names` 精确覆盖全部特征，`values` 为对应行列的有限数值二维列表。 |
| `truth.units[unit_id]` | 同三字段，但 `sample_ids` 必须覆盖独立的 `target_sample_ids`；目标行数不要求等于源行数。 |

所有键为非空、唯一字符串；预测和目标可独立重排行列。按物理行拒收源与目标重叠、跨目标重用、错特征和漏行，抽样之外的行也必须有效。perturbation_sciplex 各单元必须共享同一批 1000 个测试源、同一套特征，各有 1000 个不同的目标。实际特征身份和完整性取自冻结产品及名册，不由方法选择。

以下为**仅演示结构**的合成单元；完整三项样例见[专项测试的 `example(entry_id)`](../tests/test_native_perturb.py)，每次返回新的 `(roster, predictions, truth)`，与对应默认折兼容。

```python
unit = 'kang/stim'
roster = {'units': {unit: {'fold': 'ood:101', 'sample_ids': ['kang:0:x'],
                          'target_sample_ids': ['kang:1:x', 'kang:2:y'], 'feature_names': ['f1', 'f2']}}}
predictions = {'units': {unit: {'sample_ids': ['kang:0:x'], 'feature_names': ['f2', 'f1'],
                               'values': [[2, 1]]}}}
truth = {'units': {unit: {'sample_ids': ['kang:2:y', 'kang:1:x'], 'feature_names': ['f1', 'f2'],
                         'values': [[1, 3], [2, 4]]}}}
```

对源、目标分别按 `SHA256("cellot-handoff-v1:0:" + 限定键)` 字节序从小取至多 256 行，三个指标共用同一取样。目标按原制备读取语义先取 `float32`，预测不做此降精度；运算为 `float64`。

* `mmd_rbf` ↓：含对角线的有偏 `mean(Kxx)+mean(Kyy)−2mean(Kxy)`，核 `exp(−γ‖x−y‖²)`；六个 γ `[2,1,0.5,0.1,0.01,0.005]` 算术平均后下限取 0，不开方。无量纲。
* `l2_means` ↓：两组特征均值向量差的欧氏范数，沿用对应特征空间的量纲。
* `r2_means` ↑：两个特征均值向量间有符号 Pearson 相关，不平方、不是决定系数；常量导致分母为零时为 `null`，列入 `undefined_metrics`，`complete=false`。

`metrics` 按 `单元/指标名` 返回，不合并总体分。`counts.n_units` 和 `counts.per_unit` 分列源与目标全量数、实际计分数和特征数；不把复用的对照相加当成独立细胞。`evaluation_scope` 绑定原协议、排序单元清单摘要及实际折。`complete` 仅指该协议下完整输入和指标可定义，固定抽样不算缺失，不代表论文等价或授权排名。
