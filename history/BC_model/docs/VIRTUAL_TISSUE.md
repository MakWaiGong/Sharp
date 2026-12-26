# 治疗条件驱动的虚拟组织研究原型

> **研究用途，不是临床工具。**预测图、细胞位置和表达、基质、通讯与生存曲线均为计算结果，不是治疗后实测。代码与合成测试不证明真实疗效、生物学准确性或因果效应。训练和独立验证之前不能用于临床决策。

## 1. 能力与计算路径

`VirtualBCModel` 在现有 `BCModel` 基线/条件层级骨干外增加可选模块。旧 `BCModel` 和旧 CLI 的默认路径保持不变。扩展模型只接受调用方声明 `input_phase='baseline'` 的输入；治疗后测量、应答与生存事件只作为独立的训练或评估标签，不放入前向输入。

- **逐单元表达**：对于测量掩码 `M`，输出 `expression`, `expression_delta`, `expression_std`, `expression_mask`。输出保持输入矩阵的尺度；不会将未测基因当作测量零，也不会推断原始 counts 归一化方式。标准差仅是模型输出，除非有成对目标和外部验证，不可称已校准的不确定性。
- **细胞类型**：可显式绑定固定 `cell_type_names`；只有真实疗后单细胞类型标签可用时，类型组成损失才启用。弱监督的组成匹配不是逐细胞类型真值。spot 不能伪称为单细胞。
- **几何提案**：真实坐标、`spatial_unit='cell'` 和 `allow_cell_geometry=True` 三项齐全才输出位置、保留和后代概率提案。每个基线单元至多提出一个后代，既不证明细胞真实迁移，也不模拟完整细胞谱系；缺乏相应监督时不可使用随机头冒充已训练预测。
- **基质**：ECM 独立作为显式配准的空间测量输入，固定通道名称和顺序。有效 ECM 被编码后按声明的同组 anchor 汇入基线单元表示；未测通道、未声明配准和非基线 ECM 不得当作实测基质。RNA 不是蛋白沉积、纤维形态或组织刚度的直接测量。
- **通讯与空间**：调用方提供实际可用的 ligand–receptor 对、坐标尺度和稀疏邻接，计算按距离加权的候选相互作用；也支持显式基质通道—受体候选。无证据与测得零不同；推断分数不是实测结合或信号传导。通路基因集必须由调用者提供，不内置或杜撰生物数据库。
- **患者终点**：基线块先按患者聚合，应答只计算一次；生存头使用明确给定的时间边界、终点及删失信息，返回风险和生存概率，不输出确切寿命。条件比较不是因果获益，治疗组比较需要额外的对照、混杂控制和独立验证。

### 数学概要

对于观测单位 \(i\) 和特征 \(g\)，可用预测是

\[
\widehat{x}_{ig}=x_{ig}+\Delta_{ig},\qquad
\Delta_{ig}=\frac{[f(z_i^{\rm cond})-f(z_i^{\rm base})]^\top e_g}{\sqrt D}.
\]

仅 `expression_mask=True` 的位置有效。相同潜在状态下表达变化严格为零。预测位置可写为
\(\widehat p_i=p_i+[g(z_i^{\rm cond})-g(z_i^{\rm base})]\)，但只在显式单细胞几何模式可用。

给定发送单元 \(i\) 的配体 \(L\)、接收单元 \(j\) 的受体 \(R\)、同组稀疏边及用户定义的尺度 \(s\)，一种候选评分是

\[
C_{i\to j}^{L,R}=x_{iL}x_{jR}\exp(-\|p_i-p_j\|/s).
\]

此乘积评分要求所选值非负；不能因负值就静默截断，也不能将缺失视作零。距离与尺度必须使用同一物理单位。对于离散生存区间，\(h_k=\sigma(\eta_k)\)，区间末生存概率为
\(S_k=\prod_{j\le k}(1-h_j)\)。删失样本只贡献删失时已完整经过的区间。

## 2. 明确的数据与患者契约

详细可执行示例、字段、大小上限见 `src/bc_model/virtual_data.py` 的模块文档。manifest 使用严格 JSON 和无 pickle 的 `.npz`；训练、验证、测试按患者隔离。必须先使用**训练集**规范特征建立 `FeatureRegistry` 并保存，真实的基因别名、物种、版本和一对多映射须由上游确认。不同 panel 使用 mask，未测量不能补零冒充测量。

manifest 包含 `records`，可声明统一 `cell_type_names`、`condition_names`、`response_endpoint_names`。所有词表按训练期固定的顺序绑定到检查点，预测时须一致；未声明治疗或响应词表时，相应的条件预测或响应输出会保守地标为不可用。每条记录至少包含患者 ID、样本 ID、`split`、`baseline` 路径/`input_phase='baseline'`/`unit='cell'|'spot'` 和临床响应 `endpoint_id`。可选 `post`、治疗 `condition_id`、`transition_mode`、随访时间、患者级二分类 `response`、单个或多个 `survival` 终点、基线 `ecm` 及单独的 `post_ecm` 监督。

基线 NPZ 包含 `x[N,F]`、namespaced Unicode `feature_keys[F]` 和布尔 `feature_mask`；可以显式给出 `pos[N,2]`、`group_ids`、组成先验 `pi_prior`/`pi_valid`、附加 baseline `u`、单位 ID。随访 NPZ 独立存储，可以有不同单位数和特征 panel；随访类型标签要求细胞级输入及固定类型词表。基线 ECM 必须给出 channel 名称、值/掩码、位置、组、锚点以及基线/患者/样本来源和配准声明；治疗后 ECM 是独立目标。

代码只验证声明之间的一致性，**不能认证**身份、真实时间、治疗归属、配准、输入先验和特征词表未泄漏。前后通常是不同活检/切片，默认不假定逐细胞配对。只有明确且可审计的真实对应关系才能开启成对损失；只有声明相同物理 ROI 和坐标配准才能启用几何目标。多物理组比较须显式声明并提供对应组；默认表达分布匹配是 block 级全局矩，可能掩盖区域之间的交换。

## 3. 运行完全合成的端到端演示

以下只产生人工数据、人工监督和工程检查图；不会读取真实病人，也不证明药物效果。输出目录必须不存在，其父目录需已存在。

```bash
cd /home/yat/BC_model
export PYTHONPATH="$PWD/src"
PY=/data/conda/miniconda3/envs/cell2location/bin/python
$PY -m bc_model.virtual_cli demo --output artifacts/virtual_demo_new --steps 3
```

输出包括 `checkpoint.pt`、`config_resolved.json`、`provenance.json`、`history.json`、`audit.json`、`virtual_prediction.svg`，以及 `spatial_plots/` 内的合成细胞、表达、示例程序和不确定性 PNG。图、JSON 和控制台均标记 `SYNTHETIC` / `NOT CLINICAL`；示例基因集是人工构造的，不代表真实生物通路。无表达监督时不绘制随机表达头，无几何监督时不将随机几何当疗后位置。请更换输出路径，不要覆盖既有结果。

## 4. 训练真实清单

需由用户提供已经审计的 manifest、训练期特征 registry 和匹配的模型配置。以下是命令模板，不代表这些文件或真实疗效标签已经准备好：

```bash
cd /home/yat/BC_model
export PYTHONPATH="$PWD/src"
PY=/data/conda/miniconda3/envs/cell2location/bin/python
$PY -m bc_model.virtual_cli fit \
  --manifest /path/to/audited_manifest.json \
  --registry /path/to/train_registry.json \
  --config /path/to/model_config.json \
  --output artifacts/real_virtual_fit_new --epochs 10 \
  --survival-edges 0,6,12,24 \
  --n-ecm-features 2
```

`--survival-edges` 为研究者显式选择且有单位的观察时间分箱；没有生存标签时可以不提供。`--n-ecm-features` 仅在训练数据确实提供已声明配准的基线 ECM 时设置；通道词表仅从训练记录确定。细胞几何提案默认关闭，只有核实单细胞、同 ROI 及坐标尺度时才考虑 `--allow-cell-geometry`。程序只打开训练 split 的 NPZ；没有有效随访、响应或生存监督时会拒绝训练，不能把空间正则当成已训练的治疗预测。

检查点记录实际启用的监督任务、治疗条件、应答/生存头对应阶段、特征及基质词表、时间边界和模型配置。不能仅因头部存在就称它已经训练；生存标签在首个区间结束前被删失时不提供有效区间监督，未受监督的后续时间区间不会输出为有效风险。`state_dict` 加载会校验语义配置；旧 `BCModel` 权重和新包装模型权重并不互换。

## 5. 对独立基线样本预测

以下仍是命令模板，不能用未经信任的检查点替换路径：

```bash
$PY -m bc_model.virtual_cli predict \
  --checkpoint artifacts/real_virtual_fit_new/checkpoint.pt \
  --manifest /path/to/audited_manifest.json \
  --registry /path/to/train_registry.json \
  --split test --output artifacts/virtual_predict_new \
  --trust-checkpoint --analysis-spec /path/to/analysis_spec.json
```

预测时不会打开对应的 `post` / `post_ecm` NPZ；观测随访与临床结局不作为模型输入。结果包括患者级 JSON、带测量掩码的数值 NPZ 和预测点图；不同物理组分别展示。命令行默认在结果目录下附加 `publication_figures/`，包含可用的科研风格 PNG、PDF、SVG 和说明清单；可用 `--no-publication-figures` 关闭，Python 接口需显式调用绘图函数。图种、数据不足时的处理及参数详见 `PUBLICATION_FIGURES.md`。每个空间样本的 `analysis.spatial_heterogeneity` 还分别汇总基线和条件状态的类型多样性、邻域频率及区域软占用；区域槽在不同阶段不自动对应，类型多样性差异也不是实测治疗效应。若未训练几何，图中的治疗后表达使用**明确标注的基线固定坐标**，不伪称预测了位置变化。未见过或没有相应任务监督的治疗条件、基因、ECM 通道、临床端点和生存区间被标记为不可用；这些门控只表示共享模型在该条件/特征上曾获得监督，并不代表当前患者、区域、平台或时间点已被验证。

`analysis_spec.json` 可提供用户维护的 `gene_sets`（名称到 canonical feature key 列表）、`ligand_receptor_pairs`、`ecm_receptor_pairs`、`selected_features` 和与坐标单位一致的正数 `interaction_scale`。格式示例如下；所有名称都是**占位示例，不是真实生物通路或配体受体关系**：

```json
{
  "gene_sets": {"EXAMPLE_PROGRAM": ["RNA:EXAMPLE_A", "RNA:EXAMPLE_B"]},
  "ligand_receptor_pairs": [["RNA:EXAMPLE_LIGAND", "RNA:EXAMPLE_RECEPTOR"]],
  "ecm_receptor_pairs": [["EXAMPLE_ECM_CHANNEL", "RNA:EXAMPLE_RECEPTOR"]],
  "selected_features": ["RNA:EXAMPLE_A"],
  "interaction_scale": 50.0
}
```

实际使用时须替换为经过版本和来源审计的真实词表，并确保距离与尺度单位一致。不传该文件时不凭空创建通路或通讯先验；图不是 H&E，通讯是候选评分。数据的真实药物、时间、病人映射和特征含义仍须独立审计。

### 可选：空间重塑与 RNA 程序报告

此功能默认关闭。若需要，在分析 JSON 中显式添加 `remodeling`，并按需提供 `gene_sets`。下列字段和数值仅为**人工合成的格式示例**，不是生物标志物或临床阈值；只有当 manifest 中患者、样本、基线 NPZ 的 `unit_ids`、`group_ids`、`pos` 都与示例对齐时才可运行：

```json
{
  "gene_sets": {
    "cytotoxicity": ["RNA:EXAMPLE_A"],
    "exhaustion": ["RNA:EXAMPLE_B"],
    "antigen_presentation": ["RNA:EXAMPLE_C"]
  },
  "remodeling": {
    "coordinate_unit": "um",
    "radius_um": 50,
    "min_gene_coverage": 1.0,
    "annotations": [{
      "patient_id": "example-patient",
      "sample_id": "example-sample",
      "input_phase": "baseline",
      "annotation_source": "synthetic example; replace with audited source",
      "unit_ids": ["cell_1", "cell_2"],
      "group_ids": [0, 0],
      "tumor_definition": "synthetic tumor label",
      "cd8_definition": "synthetic CD8 label",
      "tumor_mask": [1, 0],
      "cd8_mask": [0, 1],
      "effector_mask": [0, 1],
      "immune_mask": [0, 1],
      "region_labels": ["core", "stroma"],
      "groups": [{
        "group_id": 0,
        "tumor_polygons": [[0, 0], [10, 0], [10, 10], [0, 10]],
        "region_areas_um2": {"core": 100, "stroma": 200}
      }]
    }]
  }
}
```

- `coordinate_unit`、正数 `radius_um` 和 `[0,1]` 内的 `min_gene_coverage` 均须显式指定；半径不是通用临床阈值。`gene_sets` 为调用方维护的 canonical RNA ID，抗原呈递集亦须自行提供。分数是输入表达尺度上已测基因的均值，报告匹配基因、覆盖阈值和可用单元数；不是蛋白或真实细胞活性。spot 可报告逐 spot RNA 汇总，但不可解读成逐细胞活性。
- RNA 细胞毒和耗竭程序作为连续分数单独报告，不自动推断活化或耗竭的二值状态。历史配置中的 `cytotoxic_threshold`、`exhaustion_threshold` 为兼容仍可接受，但报告明确标记为未应用；若要计算活化非耗竭的空间邻近代理，须由调用方提供有来源的基线 `active_mask`，可选 `state_valid` 标记外部状态可用性；`cd8_weights` 也只接受显式提供的基线权重。不自动将软类型概率硬化成标签，未知状态不当阴性。独立的历史 `derive_active_masks` API 仍可调用，但不是报告默认路径或经验证临床判据。
- 每条 `annotations` 必须声明基线、患者和样本、来源、有序且唯一的 `unit_ids`，以及同序的整数 FOV `group_ids`。只有注释的单元 ID 和逐单元组 ID 均与基线 NPZ **完全一致**，且基线坐标存在时，才计算细胞级空间指标；每个 FOV 必须使用独立组 ID。需要 `tumor_mask` 或 `cd8_mask` 时必须同时说明对应标签定义；可选 `valid_mask` 标记可靠类型，未知不得作为阴性。`region_labels` 中 `core`、`stroma` 是两区，`other` 表示已知不属于两区；未知填 `null`。区域面积必须是对应组的真实有效面积（µm²），不是根据点数估计。
- 肿瘤邻域 CD8 富集是在同组半径邻域排除自身后，逐肿瘤中心的 CD8 比例均值与同组背景比例之比；分子和背景均只统计有效标签子集，未知标签会被排除并可能造成选择偏差。`permutation_count` 大于零且明确指定 `permutation_seed` 才计算另行命名的组内置换 Z 分数，零方差时不可用；这不是 GSEA NES。报告分别给出肿瘤中心覆盖、已活化 CD8 靠近肿瘤比例、状态已知 CD8 同时活化且邻近比例，分母和未决计数各自明确；均为邻近代理，不证明膜接触。
- 边界/巢距离使用给定肿瘤多边形并取**中位数**；巢内距离为零。兼容字段的边界距离无符号并混合内外，另有专门的肿瘤外 CD8 边界距离及独立可用性；多个多边形相交、接触或嵌套时边界距离保守标为不可用。核心/基质密度及比值要求真实有效面积和可靠标签，零分母不可用。
- 窗口覆盖统计要求 annotation 的 `window_ids`（与单元对齐）和 `window_boundary_note`，以及配置中的 `low_coverage_threshold` 和 `min_tumor_centers`；还需明确肿瘤、CD8 和基线 `active_mask`。只按同 FOV 内的已判定肿瘤中心汇总，低覆盖为严格小于调用者阈值；报告窗口 IQR、低覆盖比例、样本数和排除数。视野边缘与组织空洞不自动校正，调用者必须审计；无上述信息时不可用，不伪造窗口或阈值。SIBI 没有经指定并验证的公式与 CAF/ECM 证据时始终不可用。
- 报告在 `analysis.remodeling` 中分开记录基线表达、受监督覆盖的模型预测表达与基线空间结果。仅有表达方差监督时不输出疗后表达均值；输出可用性依赖相应的训练任务与特征覆盖，不能证明当前患者的逐单元预测准确。报告不再由 RNA 阈值自动产生二值活化状态；基线空间活性需要调用方显式提供 `active_mask` 和对应的可用性。没有受监督表达时不使用随机头；患者、样本、单元或其逐位分组不匹配时空间指标不可用。目前不假定基线硬标签、多边形与面积适用于疗后，故疗后空间指标明确标为不可用。各阶段可用单元及基因可能不同，不能直接把两个均值之差当作治疗效应。标签、坐标单位、边界、面积与时间来源均为调用方声明，程序不能独立证明其真实性。

**检查点安全**：当前环境 PyTorch 2.5 的 `weights_only=True` 也不能保证不可信文件安全。只在显式信任来源后加载自己生成并保管的文件；`--trust-checkpoint`、ZIP 容器检查或模型配置一致性不是安全认证。

## 6. 独立评估与未完成的科学验证

对已经生成的预测，可在单独步骤中读取对应划分的随访/终点标签，结果不会反向进入模型或改变检查点：

```bash
$PY -m bc_model.virtual_cli evaluate \
  --prediction-dir artifacts/virtual_predict_new \
  --manifest /path/to/audited_manifest.json \
  --registry /path/to/train_registry.json \
  --split test --output artifacts/virtual_evaluation_new
```

`evaluation.json` 包含按共同特征和掩码比较的非配对表达分布误差、相同掩码的治疗前不变基线、可用类型组成和基质通道分布比较、患者级应答指标和按终点/时间区间的 Harrell C-index。单一类别、无可比生存对或缺标签时相应指标为 `null` / 不可用；训练 split 不构成独立验证。hash 检查保证文件一致性而非来源真实性，也不能替代患者分组的外部审计。

如需基于预设阈值计算患者级敏感度、特异度、混淆矩阵和其他分类指标，可向上述 `evaluate` 命令追加 `--response-threshold 0=0.5`；可重复指定不同端点，例如再加 `--response-threshold 1=0.7`。数字仅为**语法示例，不是推荐阈值**；左侧为模型响应端点 ID，右侧为 `[0,1]` 内概率，等于阈值判为阳性。程序不从测试标签选择阈值，也不能证明阈值已预先确定。未传该参数时保持原报告；零分母、该端点无匹配患者时对应指标为 `null` / 不可用。多切片仍按患者/端点评价一次；带删失生存结局使用单独的 C-index，不把它当成二分类响应指标。

- 同一患者所有切片、FOV 与时间点必须同属一个数据划分；特征注册表、类型词表、预训练、标准化、药物和终点映射的训练范围均需独立审计。
- 对未配对的真实前后切片，应比较患者/细胞群的表达、通路、组成、区域与邻域分布；只有真实逐单元对应才能计算逐单元预测区间覆盖。外部队列、患者留出、各通道覆盖和不确定性校准都要单独报告。
- `virtual_metrics.py` 提供按共同特征的分布误差、显式配对时的区间覆盖及右删失 Harrell C-index。C-index 不是临床校准、净获益或治疗因果效应。
- 目前 HCC 与 cSCC 原始数据包仍有配准、标签或 crosswalk 等未决问题；参阅工作区数据清单。不能把研究原型与合成结果当成患者级疗效、空间预测或生存验证。
