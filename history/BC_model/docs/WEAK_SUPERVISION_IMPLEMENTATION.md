# 患者级弱监督 MVP（研究代码）

本模块是可调用组件，另由 `WeakJointBCModel` 显式 opt-in 接入既有联合训练器，见 `WEAK_JOINT_INTEGRATION.md`；旧模型默认行为不变，本次没有真实训练。不是注意力 MIL，不提供临床预测、伪标签或自动切分。原始二元终点按 `(source, endpoint)` 明确分头；调用方必须提供真实原始字段与事先确定的编码，不得把不同终点、疾病或 R/NR 误称严格 pCR。PR/SD/PD 不是二元标签，不能在此隐式合并。

## API

- `sample_patient_bag(blocks, *, max_blocks, seed=0)`：输入一个患者的 `ObservationBlock` 序列；检查所有输入 patient ID、唯一块 sample ID 及显式 `metadata['input_phase'] == 'baseline'`，然后对 seed/患者/块 ID 取稳定 SHA-256 排序，最多选 `max_blocks` 个，再按 sample ID 排序返回 tuple；不依赖标签和输入顺序。sample_id 必须是块唯一键，同一样本多块由调用方分配稳定唯一块键。抽样只限制块数，不限制每块观测数；空间邻域在块内仍由 BC 编码器计算。
- `PatientWeakSupervisor(encoder: BCModel, endpoint_keys, *, freeze_encoder=True)`：传入 `BCModel` 或 `JointBCModel.core`，`endpoint_keys` 为有序 `(source, endpoint)` 对列表，每对一个独立线性头。冻结是原位操作，会冻结传入编码器，冻结时持续 eval；不要与需训练的其他任务共享该实例。没有实现 Joint STAIG 额外上下文路径，不能声称复用了该融合。训练侧需按既定方案控制模式和优化器。
- `model(blocks, *, source, endpoint, max_blocks, seed=0)`：只接收注册的键；检查所有块后采样；清除 targets、targets masks、先验、干预/疗后相关条件，调用 BC 原始 forward 并使用 `output['baseline'].pooled`。结果包含标量 `logit`、患者 `representation`、`patient_id`、被选 `sample_ids`、来源、终点和 `aggregation`。单块内按原 BC 聚合，块之间等权均值；不是观测数加权的全局均值，ROI/块数不是患者数。预先固定块构造、采样上限和种子。
- `patient_binary_loss(outputs, targets, masks)`：序列长度相同且非空，仅接受同一来源与端点、每个患者最多出现一次的前向结果；`masks` 是 Python bool，False 忽略相应目标，True 要求有限二元标量。对有标签患者做均值 BCE-with-logits；全无标签返回可反传的零，训练器应跳过该 batch 的 optimizer step，避免权重衰减或动量造成更新。不同头分别调用损失并由训练器明确组合权重。

示意（仅接口，不执行训练）：

```python
from bc_model.weak_supervision import PatientWeakSupervisor, patient_binary_loss
weak = PatientWeakSupervisor(joint.core, [('cohort_A', 'original_binary_endpoint')])
out = weak(baseline_blocks, source='cohort_A', endpoint='original_binary_endpoint',
           max_blocks=8, seed=17)
loss = patient_binary_loss([out], [label_or_none], [label_is_known])
```

## 责任和安全边界

患者身份、时点及块 ID 是调用方声明；程序不能证明其真实或识别跨患者重复观测。调用方必须先建立跨来源患者去重及训练/验证/测试/医院隔离，确保同一观测不在多个块或患者中重复，且输入及编码器预训练、标准化、特征选择、空间上下文等均仅来自被批准的治疗前训练侧；不得把 post 信息或测试患者用在训练、预训练或统计拟合。模型无法核验表达矩阵本身、metadata、预训练权重或外部来源是否泄漏。独立端点语义、标签正确性、缺失掩码和病例数由调用方核验。

正式训练前应预先规定最低患者数和每类别数、无类别头跳过、基线对照和评价；本组件不检查整个训练折类别覆盖，也不计算类别权重。不能把 minibatch 类别缺失误认为全训练折缺失。每患者损失仅在调用方保证不同批次和训练采样规则的前提下具有患者级解释。无限制的块内部观测数、模型计算和不可信输入的资源消耗应由调用方控制。

保存 `state_dict()` 而不是模型对象；加载使用 `torch.load(path, map_location='cpu', weights_only=True)`，只从可信来源读取，创建同配置编码器及完全相同顺序的头，再 `load_state_dict`。额外状态核验端点顺序、冻结标志与聚合版本；需另行保存及审核 BC 配置、特征注册表、编码器来源和预处理契约。不要使用不安全的 pickle 模型加载。PyTorch 权重专用加载并不替代来源认证或资源安全审查。模块不执行任何 checkpoint 读取。

合成测试命令（不创建 pytest 缓存或字节码）：

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src /data/conda/miniconda3/envs/yat_bc/bin/python -m pytest -p no:cacheprovider tests/test_weak_supervision_contract.py -q
```
