# 单药向量与目标给药方案（研究用途）

本实现是**未进行临床或科学验证的研究代码**；加入词表和可训练参数不代表已有真实药物向量完成训练或验证。输入记录、患者身份、基线/随访时序、审核人和证据均由调用方声明，代码不验证声明真实性、不建立因果性，也不能把模型输出当成临床治疗建议。

## 语义与安全边界

- 一种药物对应 `regimen_encoder.drug_embedding` 的独立可学习行。ID 0（nivolumab）有效，**不是 padding**：填充由布尔 mask 表达。相同阶段药物向量求和，阶段顺序经 GRU 编码；同阶段 ID 排列不影响结果，阶段间次序保留。不同阶段可以重复同一药物；同阶段重复拒绝。剂量、给药间隔、起止时间和药物相互作用未单独建模，也不虚构。
- 支持两个相互独立的冻结绑定：`bc-single-drug-vocabulary-v1` 的**原始文件字节** SHA-256 为 `a76d92782a9a8cb1b930d17bb5312ccca09579a9d1288ac82fa8eecd1f629573`；`bc-single-drug-vocabulary-v3` 为 `4c4912fd5ee84a7c99d9cbfbe52f1d765122e95ffca72a5f0c554d89955b1081`。同时严格核对各自固定的有序名称及连续 ID。v3 保留 v2 的 0–10，并追加 11 lenvatinib、12 durvalumab、13 tepotinib、14 gemcitabine；v2 本身不是支持的绑定。checkpoint 的 model config、模型 extra state、元数据和预测报告记录版本、hash、名称；这些只是身份一致性检查，不是签名或临床证据。修改文件字节、重排、换 ID、混搭版本/hash/名称或其他版本均拒绝。
- v3 仅增加可建立新模型的词表身份，不自动扩容、转换或加载 v1/legacy 权重，也不表明任何新增药物、方案或参数已训练或验证。需要重新建立模型并通过独立合法的真实训练与覆盖审查，不能由词表推断个体暴露。放疗、SBRT 和 FUS 不是药物，不能作为药物 ID；存在非药物干预的方案仍不支持 regimen 条件路径。
- 新 `transition_mode: "regimen"` 和旧 `transition_mode: "drug"` 的 `condition_id` 是**两套不同的语义与参数**，新模式要求 `condition_id: -1`，不把 drug_id 放进 condition_id。旧 checkpoint 的原有条件 embedding 可按 legacy 路径 strict 加载；不会将旧行迁移为单药向量，也不能严格加载到新增 regimen encoder 的模型。训练和预测要求显式提供一致的词表文件；旧 checkpoint 不接受新词表。
- `scope` 必须是 `post_baseline_target`：这是附着在基线输入记录上的**基线之后拟评估的目标方案**声明，不证明基线时已经暴露、实际遵循了方案、或随访时暴露已发生。患者分组/患者级方案不等于样本时点的暴露；尤其不得把 HCC List A/B 自动传播为 Pre 已用药。
- `treated` 与有证据的 `untreated` 不同；`unknown`（未知）和 `unobserved`（未观测/未记录）也互不相同。非空列表不能代替未知；null、空列表或 padding 均不得当作未治疗。当前只有经审核的完整 treated/untreated 才能进入 `regimen` 条件路径。`unknown`/`unobserved` 可用 `transition_mode: "disabled"` 保存声明，但不可伪造治疗条件训练/预测。即便对已知方案，实际依从、暴露和后续数据仍须单独核验。
- 条件路径必须 `complete: true`、`order_confirmed: true`、`reviewed: true`，并提供非占位的审核人与证据，及明确的 `non_drug_interventions: []`。放疗等非药物干预、未确认的二选一、时间顺序不完整的组合或不明确是否存在非药物干预均不支持进入该路径；它们不会被静默删除或当作完整药物方案。未知字段（包括 dose/time）报错；现有 `horizon` 是调用方另行提供的全局预测时距，不是此处推导的药物剂量或给药时间。
- 不读取或自动转换 `drug_mapping_v1` 的逐样本 TSV 做训练。训练时任何训练记录的任意嵌套位置含 `automatic_training_allowed` 字段都会拒绝，不论值为 false 还是 true；generic `reviewed` 无权覆盖来源限制，也没有实现解除交接表限制的授权流程。新 regimen 训练记录另外必须具有独立的 `training_authorization`（见下），预测不需要且不会将其作为模型特征或监督依据。该授权及 `source_policy` 只是调用方声明；来源标志被删除、篡改或伪造时不能自动识别，缺失标志不证明许可。独立验证研究级、患者级、样本级、方案及暴露时间之间的关联。
- 预测只在**精确完整方案及阶段顺序**、对应任务、表达 feature / ECM channel 及 response endpoint / survival endpoint 和时间 bin 均存在训练覆盖时标记对应输出可用。单药监督不推出联合方案监督；反转阶段不视为同一方案。相同患者的所有 block 的完整规范化方案声明（包括完整性、非药物干预、审核人和证据）必须一致，阶段内部的药物排列除外；不同审核文本也保守拒绝，避免只导出第一块而丢失信息。覆盖是训练声明，不证明该患者、样本、通道、随访时点有监督或预测准确。
- 新药模型当前**不支持带 validation-config 的训练期选模/早停**：现有验证逻辑未实现按目标方案监督覆盖的筛选，故显式拒绝。独立药物评价必须提供与预测 overview 的 checkpoint SHA-256 一致的原始 checkpoint、同一词表以及 `--trust-checkpoint`；加载前必须自行确认 checkpoint 来源可信，`torch.load(weights_only=True)` 不是完整安全边界。评价重新核对任务/方案、特征/通道及临床 endpoint/bin；当前药物 checkpoint 的独立评价只支持 `regimen` 模式记录，其他模式明确拒绝。旧模式评价无需新增 trust 选项。哈希不证明文件可信或标签正确。旧模式评价为保持原有兼容性，不默认加载 checkpoint；若可修改报告中的所有药物绑定痕迹被协同删除或伪造，无法只凭该报告证明它原本是 legacy 模型，严格来源认证需要外部可信 checkpoint 身份或认证机制。

## 新 regimen 记录

以下是**格式示例，不是真实患者数据**。`stages` 外层数组表示明确的先后顺序，内层为同阶段联合用药。调用方必须对审核人和证据填写其实际信息，而不是照抄示例。

```json
{
  "transition_mode": "regimen",
  "condition_id": -1,
  "training_authorization": {
    "authorized": true,
    "authorized_by": "example_training_authorizer",
    "evidence": "example_training_permission_reference",
    "source_policy": "independent_nonrestricted_manifest"
  },
  "regimen": {
    "scope": "post_baseline_target",
    "status": "treated",
    "stages": [[3, 4], [5]],
    "complete": true,
    "order_confirmed": true,
    "reviewed": true,
    "reviewed_by": "example_reviewer",
    "evidence": "example_independently_reviewed_source",
    "non_drug_interventions": []
  }
}
```

`training_authorization` 是训练记录上的独立人工许可声明：审核者、依据及来源策略必须由调用方真实提供；不能以此宣称或自动解除交接来源的限制。测试/预测记录可以省略该字段。上例的 `[3,4]` 和 `[4,3]` 等价，交换两阶段则不同。词表的 5/6 是两种不同药物；如果实际使用的是哪一种尚未知晓，不能用 `[5,6]` 编造成联用，也不能选择其一冒充已确认。`untreated` 必须显式标注 `status: "untreated"`、`stages: []`、已审核及完整，并明确没有非药物干预；`unknown` 和 `unobserved` 则要求 `stages: null`、`complete: false`、`order_confirmed: false`，不能用于条件路径。

## 可复制的纯合成训练、预测、评价

以下仅创建全新临时目录和合成 NPZ/manifest/config；不写入交接目录或真实数据。需在 shell 中指定已审阅的本版本原始词表文件。示例中的审核人、标签、数据和患者均是合成的；同一个小合成示例绝非准确性验证。

```bash
export PY=/data/conda/miniconda3/envs/yat_bc/bin/python
export PYTHONPATH=/home/yat/BC_model/src
export PYTHONDONTWRITEBYTECODE=1
export BC_DRUG_VOCAB=/data/yat/BC/drug_mapping_v1/drug_vocabulary.json
export DEMO="$(mktemp -d /tmp/bc-synthetic-drug-XXXXXX)"
"$PY" - <<'PY'
import json, os
from pathlib import Path
import numpy as np
from bc_model.feature_registry import FeatureRegistry

p = Path(os.environ['DEMO'])
registry = FeatureRegistry.from_training_keys(['RNA:A', 'RNA:B'], 'synthetic-reference-v1')
registry.save(p / 'registry.json')
config = {'n_features': 2, 'n_cell_types': 2, 'n_phenotypes': 2, 'd_model': 8,
          'n_regions': 2, 'n_layers_base': 1, 'n_layers_transition': 1, 'n_conditions': 2,
          'n_programs': 2, 'n_spatial_stats': 2, 'n_distribution_points': 4,
          'u_dim': 2, 'k_neighbors': 1, 'dropout': 0.0}
(p / 'config.json').write_text(json.dumps(config), encoding='utf-8')
for filename, shift in [('base.npz', 0.0), ('post.npz', 1.0)]:
    np.savez(p / filename, x=np.array([[1., 2.], [2., 3.], [3., 4.]], np.float32) + shift,
             feature_keys=np.array(['RNA:A', 'RNA:B']), feature_mask=np.array([True, True]))

def row(split, name, stages):
    result = {'patient_id': name, 'sample_id': name + '-baseline', 'split': split,
            'endpoint_id': 0, 'condition_id': -1, 'transition_mode': 'regimen',
            'regimen': {'scope': 'post_baseline_target', 'status': 'treated', 'stages': stages,
                        'complete': True, 'order_confirmed': True, 'reviewed': True,
                        'reviewed_by': 'synthetic_reviewer', 'evidence': 'synthetic_only',
                        'non_drug_interventions': []},
            'baseline': {'path': 'base.npz', 'input_phase': 'baseline', 'unit': 'spot'},
            'post': {'path': 'post.npz', 'input_phase': 'post', 'unit': 'spot',
                     'sample_id': name + '-post'},
            'response': 1 if split == 'train' else 0}
    if split == 'train':
        result['training_authorization'] = {'authorized': True, 'authorized_by': 'synthetic_authorizer',
            'evidence': 'synthetic_training_permission', 'source_policy': 'independent_nonrestricted_manifest'}
    return result

records = [row('train', 'synthetic-single', [[0]]),
           row('train', 'synthetic-single-two', [[2]]),
           row('train', 'synthetic-combination', [[0, 1]]),
           row('train', 'synthetic-sequence', [[3, 4], [5]]),
           row('test', 'synthetic-test-single', [[0]]),
           row('test', 'synthetic-test-combination', [[1, 0]]),
           row('test', 'synthetic-test-sequence', [[4, 3], [5]]),
           row('test', 'synthetic-test-unseen', [[0, 2]])]
(p / 'manifest.json').write_text(json.dumps({'response_endpoint_names': ['synthetic-R0', 'synthetic-R1'],
                                            'records': records}), encoding='utf-8')
print('SYNTHETIC ONLY:', p)
PY
"$PY" -m bc_model.virtual_cli fit --manifest "$DEMO/manifest.json" --registry "$DEMO/registry.json" \
  --config "$DEMO/config.json" --drug-vocabulary "$BC_DRUG_VOCAB" --output "$DEMO/fit" --epochs 1 --figure-synthetic
"$PY" -m bc_model.virtual_cli predict --checkpoint "$DEMO/fit/checkpoint.pt" --manifest "$DEMO/manifest.json" \
  --registry "$DEMO/registry.json" --drug-vocabulary "$BC_DRUG_VOCAB" --output "$DEMO/predict" \
  --split test --trust-checkpoint --figure-synthetic
"$PY" -m bc_model.virtual_cli evaluate --prediction-dir "$DEMO/predict" --manifest "$DEMO/manifest.json" \
  --registry "$DEMO/registry.json" --checkpoint "$DEMO/fit/checkpoint.pt" \
  --drug-vocabulary "$BC_DRUG_VOCAB" --trust-checkpoint --output "$DEMO/evaluate" --split test --figure-synthetic
```

在 `predict/patient_*.json` 中查看 `treatment_condition.regimen`（固定 scope、status、规范化 stages）、`regimen_drug_names_by_stage`、词表版本/hash、可用任务和各项 availability；`regimen_declaration` 保留审核与证据声明。示例中 `[0,2]` 未见训练，不应被当作有监督输出。检查真实数据前必须独立审核拆分、患者身份和标签时序，且仍不能把研究预测当作测量结果。
