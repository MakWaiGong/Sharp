# 多模态输入契约 MVP

## 范围和公开 API

`bc_model.multimodal_input.Feature(key, original_id, channel_kind='biological', gene_ids=())` 保存原始身份、完整命名空间键和可选的原样基因映射。RNA 使用 `RNA:...`，GeoMx RTS 使用 `PROBE:<PKC或面板版本>:<probe>`，蛋白使用 `PROTEIN:<面板或抗体版本>:<channel>`；键必须准确存在于调用方提供的冻结 `FeatureRegistry`，不做别名转换、合并或映射推断。RTS 多 GeneID 放在 `gene_ids`，不会选择其中一个。蛋白或探针控制通道设 `channel_kind='control'`；不明设 `unknown`，两者默认不进入特征 mask。

`prepare_input(...) -> MultimodalInput` 接收外层**已解析**的矩阵及来源元数据，为纯函数；不打开文件、不读取 train/test、不做拟合、标准化或数据驱动筛选。真实数据准备器可直接传入 ROI/细胞×特征的嵌套数值（支持常见二维数组）、来源原始 record ID、Feature 列表、与矩阵同形的 `reasons` 和布尔 `record_present`。必须提供 `source_id`、`source_file`、`transform_version`、`modality`（rna/probe/protein）、`unit`（spot/cell/aoi/roi/fov）、`scale`；不明尺度显式填 `unknown`，不宣称计数尺度。所给 `source_file` 是原样来源说明，函数不访问它。对象为块级 patient/timepoint，未知用 None，不按 record ID 猜测。

`reasons` 取 `observed`、`unknown`、`not_assayed`、`missing_value`、`qc_failed`；可选的同形 `reason_details` 保存来源原始原因文本；缺记录必须 `record_present=False`、value=None；如无依据则标 `unknown`，有来源证据时可保留 `not_assayed`、`missing_value` 或 `qc_failed` 原因，不能从缺记录本身推断原因。已存在记录可以标 unknown；observed 必须记录存在且值有限。明确观察到的零参与 mask；QC 失败/控制/未知/缺失不参与，有限原值仍保留。不可从数值零或无记录反推实验未测。`feature_mask` 由这些事实计算，不能单靠值推断。调用方提供原因的真实性需要上游核实。

`MultimodalInput.to_dict()/to_json()`、`MultimodalInput.from_json(text)` 提供版本化 JSON 内存序列化，包含原始值、原因、记录存在状态、原始身份及可选坐标；不存在隐式持久化。请只使用 `prepare_input` 或 `from_json` 构造受校验对象，直接实例化 dataclass 不校验。

`to_observation_block(data, registry, *, sample_id, assay_id, unit_id)` 为 RNA / probe / protein 构造 `ObservationBlock`：严格冻结特征编号，不修改 registry；保留有效零及所有有限原始值，None 仅在传输矩阵占位为零，同时 feature_mask 为 False，完整原值、原因、原始记录及丢弃行索引留在 `metadata`。全缺行被排除，全缺块返回 None；缺患者使用 None，不采用旧默认值。下游每条分支和损失必须严格索引 mask，不能把占位或 QC 失败值作为监督。由于保留 QC 原值，绝不能无 mask 运算。`assay_id`/`unit_id` 必须由调用方按模型的冻结词表指定；本模块不建立或拟合词表。桥接默认 float64，也可明确指定 `dtype=torch.float32`；后者可能舍入，原值保留于 metadata，溢出则拒绝。`input_phase` 由调用者明确声明 baseline/on_treatment/post/unknown，默认 unknown，绝不推断 baseline；`spatial_unit` 取观测单位而非坐标长度单位。调用方负责验证阶段声明。

**探针 opt-in：** 输入块保留 `probe` 模态和 PROBE 命名空间；须使用 `ProbeBCModel` 或显式启用 `ProbeJointBCModel`，旧 `BCModel` 仍明确拒绝。`ProbeBCModel.from_legacy()` 在新实例复制旧权重，新增独立的未训练探针值编码器，不改变旧模型或旧检查点。联合开发入口通过 `--probe-encoder` 显式启用，checkpoint记录新契约；STAIG 只处理符合条件的RNA，探针明确回退。`prepared_multimodal.py` 可将已解析的限定大小的稀疏探针矩阵/蛋白汇总转为输入，但不是文件读取、身份验证或多模态配对；须由外层核验来源、许可、分区并读取。合成前向通过不代表真实数据训练或跨平台泛化。

## 空间与任务责任

可传实际 `coordinates`（N×2）、可选 `coordinate_unit`、每行真实 `spatial_groups`。有坐标无 group 时仍保留原始坐标，但不向旧块提供 pos，避免旧接口缺 group 时隐式合并；有坐标和 group 才透传二者。未知单位保留 None，可计算的相对空间不代表绝对物理距离；报告绝对距离前需核实单位。调用端负责检查 group 确实对应物理 FOV、禁止跨 FOV 边以及坐标系和患者一致性；此层不生成边。不同样本、患者或坐标系不得在未经验证时共享 group。没有坐标不合成坐标。

A 可由调用端在缺患者情况下选择表达子路径；B/C 必须由调用端验证真实患者、时间点、结局和任务条件后过滤。本模块不执行任务资格校验、不证明患者身份、不检查跨数据源患者冲突、不按行序配对模态；训练/验证/测试患者隔离、潜在重叠治理以及训练折内拟合均由调用端负责。禁止将该契约作为患者级隔离或模型表现证据。

## 合成测试

```
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src /data/conda/miniconda3/envs/yat_bc/bin/python -m pytest -p no:cacheprovider tests/test_multimodal_input_contract.py
```

测试仅使用内存合成数据，不访问医院数据或真实测试标签，不训练模型。旧 checkpoint/模型对新模态兼容性并未在此验证。
