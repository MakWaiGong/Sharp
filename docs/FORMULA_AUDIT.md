# 公式覆盖与临床信息泄漏独立审计

- 审查者：math-qa；共享任务：task-8、task-14，以及获授权的 task-12 独立复验；最终更新：2026-12-04。
- 范围：只读审查数学实现、临床边界、registry/H5AD 入口及其修复。授权写入本报告、[泄漏回归测试](../tests/test_leakage_regression.py) 与 [registry 审查测试](../tests/test_registry_audit.py)；未修改开发实现、共享 schema、原始数据，未安装依赖。
- **最终状态：task-8/task-14 已完成；task-12 的 sender π、类型无自环、spot-query attention 三项原稿差异均已独立复验 CLOSED。150 项现有回归 + 6 项独立手算/解析梯度 oracle 全部通过；执行前后源码哈希一致。registry/患者来源/物理分组原失败均已关闭。** 仍保留 condition 仅 seed 注入和特征编码聚合近似，不能宣称整个模型已全面逐式复现原稿；详见第 7.3、8 节。
- 版本说明：第 2 节更新为当前类型公式；第 4、7.1 节保留明确标注的历史执行记录。第 8 节是最终验收证据与源码指纹。历史探针不得直接当作新版本验收，尤其 one-hot π 下 query 梯度为零本来就是正确退化边界。
- 结论适用于小型 CPU 工程原型的张量/梯度/接口行为，不代表临床性能、因果效应、空间域生物学真实性或来源真实性认证。

## 1. 当前结论

1. **已有证据支持**：每个实际空间消息层重新计算软 S，S 参与区域池化、SᵀAS、区域交互及回流；不是仅展示分区或使用 argmax 断开梯度。最终报告 S 来自最终 Z 的额外 readout，与逐层消息 S 区分。
2. **已有证据支持**：baseline 的计算路径先于条件上下文，且不读取 targets/target_masks。治疗条件、时间、post 观测标签不能通过这些字段进入 baseline 表示。响应预测使用预测的 baseline/conditional 表示，不使用观测 post 标签。
3. **已有证据支持**：空间/区域信息在 group 内独立传播。重叠坐标的不同 group、联合与拆分前向、跨 group Jacobian、每组独立标签重命名均已覆盖。
4. **已有证据支持**：缺 π 真实旁路 H；无 P 不产生区域/空间结果；测量 mask 在非线性前清除不可用值；valid LR=0 与 LR 不可用保持不同可用状态。
5. **已有患者级证据支持**：32 项低层泄漏/患者聚合/患者 BCE 测试通过；跨患者/终点/治疗/随访/phase 拒绝、重复 sample 拒绝、equal-block 聚合、标签不进入预测、一次 BCE 解析导数、masked connected zero 和两个 baseline block 的反向均已实际验证。但训练 driver 是否按此 API 使用，以及裸 Tensor 标签是否正确 join 到患者，仍不是该接口可自动认证的事项。
6. **确认的规模限制**：区域成对监督的分块仅限制单次工作矩阵，不消除 autograd 累积保存的 O(N²) 内存。见第 5 节实测；这不是当前小型 smoke 的数值失败，但必须限制大 slide 的监督规模或改变策略。
7. **确认的临床边界**：input_phase 是上游声明，不是样本来源真实性证明。X、π、LR、U、预计算图像表示及其估计器都必须只来自允许的 baseline 信息；系统不能仅凭张量或自由文本来源字段判定它们是否来自 post 或测试患者。
8. **R1 已修复并独立验收**：初始 float32 MMD 在共同偏移 1e4 下为 0.0800203085，独立 float64 显式差分公式为 0.1578731424；1e20 有限输入出现 NaN 反向。task-9 改为 float64 直接差分及累计后，两项原样保留的回归通过，包含偏移 case 的解析参考梯度比较；首轮修复后全量 97 项通过。超出安全 float64 平方距离范围的描述符现显式拒绝。
9. **R3 及追加边界均已修复并独立验收**：负 density/counts、负值/非法完整 composition 的 10 个原失败子用例通过；随后补出的 partial composition 已观测质量>1 反例（`[1.2,NaN,0.1]`、`[0.8,NaN,0.7]`，post/base 共 4 子用例）也在 owner 修复后通过。部分观测不要求质量恰为 1，但已观测质量不能超过 1（实现采用明确数值容差）；masked 值、合法 partial、anti-copy 和 signed program 保护均保留。最终全量 98 项通过。
10. **R2 保留的保守策略**：`use_pi_branch=False` 时只要 block 仍带 valid π，composition_base 的对应行也仍被 anti-copy gate 排除，即使前向未使用该先验。lead/实现负责人选择在本版保守保留并明确记录；这不造成标签泄漏，但 π ablation 的有效监督集会变化。R1–R3 最初由 [HEADS_REVIEW](HEADS_REVIEW.md) 报告，本审计独立复现并固化了 R1/R3；R2 引用该审查及负责人确认，不冒充本轮独立实测。

11. **task-12 三项差异已关闭**：独立固定 H 手算和 forward hooks 验证 sender 丰度、严格非 self 消息与 mixed-π query 归一化及解析梯度；不是只依赖开发者测试，详见第 8 节。
12. **task-14 已关闭可复现来源/分组缺陷**：31 项原断言通过；等长不同 registry、伪造 SHA 但错误 key→ID 均被计算前拒绝；partial/placeholder patient 不再误标 verified，物理 group 组合所有可用父键。`train_only`、phase 和 canonical mapping 仍需上游来源保证。

## 2. 公式覆盖矩阵

记 N 为 unit 数、F 为特征数、D 为表示维数、K 为类型槽数、R 为区域槽数、B 为 group 数、A 为只依赖 P/group 的邻接。这里的 H 是潜在类型/状态槽，不是具有真实单细胞坐标的实测细胞。

| 环节 | 当前实现公式/含义 | 源码证据 | 验证与边界 |
| --- | --- | --- | --- |
| 测量编码 | `e_i = Σ_f M_if[φ_mod(x_if)E_f + B_f]/Σ_f M_if`，再线性投影、assay/unit/modality embedding、LayerNorm | [encoders.py:72–101](../src/bc_model/encoders.py#L72-L101) | canonical ID 排序与分块；顺序/分块不变；实测 0 不等于缺失；masked NaN/Inf 不影响输出且输入梯度为 0 |
| 初始类型槽 | `H_ik = LN(Z_i + E_k + Wπ π_ik) q_i`，`q_i=valid_i·confidence_i`，未提供 confidence 时仅用 valid | [backbone.py:224–268](../src/bc_model/backbone.py#L224-L268) | 缺 π 返回 H=None；无 π 时 Z 仍可训练；invalid π 行梯度为 0。confidence 是启发式门控，不是已校准概率 |
| 局部类型交互 | `m_k=Σ_{j≠k} π_j·sigmoid(g_jk)·Vh_j/(ε+Σ_{j≠k}π_j)`；LR 的 public [sender,receiver] 转为内部 [receiver,sender]，观测状态只入 gate | [backbone.py:99–124](../src/bc_model/backbone.py#L99-L124) | sender π 手算、消息对角严格 0、零 sender 梯度 0、LR 方向及实际 forward 调用均通过；仍不是完整跨细胞信号机制 |
| 类型→unit query 汇总 | `α_j ∝ π_j exp(q(Z)ᵀk(H_j))`，`summary=Σ_j α_j H_j`，随后线性 value 投影；π=0 精确屏蔽，全零行输出 0 | [backbone.py:126–142](../src/bc_model/backbone.py#L126-L142), [156–162](../src/bc_model/backbone.py#L156-L162) | mixed π 的权重和解析 Z 梯度与独立 oracle 一致，forward pre-hook 证明使用了 query readout；不额外插入 sqrt(D) |
| unit 空间消息 | `Z ← LN(Z + W·mean_neighbors(Z))`；无邻居得到 0 消息 | [backbone.py:31–37](../src/bc_model/backbone.py#L31-L37), [126–129](../src/bc_model/backbone.py#L165-L168) | A 只来自真实 P 和 group；稀疏 index_add，不做 unit 全连接注意力 |
| 每层软分区 | `S=softmax((MLP(Z)+W_n mean_A(Z)+W_u U)/τ)` | [backbone.py:144–148](../src/bc_model/backbone.py#L144-L148), [128–130](../src/bc_model/backbone.py#L167-L169) | 行和 1、每层不同张量、随测量输入改变；每层 S→最终 Z/H 真实非零梯度 |
| 软区域池化 | 对每 group：`m=Sᵀ1`，`T=(SᵀZ)/max(m,1e-8)` | [backbone.py:40–53](../src/bc_model/backbone.py#L40-L53) | group 内独立；mass 与 S 数值/导数匹配；空槽/近空槽、singleton 和空边图保持 finite |
| 区域图与消息 | 公开 `G=SᵀAS`（含对角）；内部 `G'=G⊙(1-I)⊙sigmoid(QT·KTᵀ/√D)`，按行归一化，再残差/FFN | [backbone.py:169–181](../src/bc_model/backbone.py#L169-L181) | raw G 与显式线性代数/导数匹配；运行时向 G 增加巨大对角不改变 Z/H/S，验证内部去对角 |
| 区域回流 | 各 group 独立 `Z ← LN(Z+W_r S T')`，再 unit→type 和 FFN | [backbone.py:182–193](../src/bc_model/backbone.py#L182-L193) | 实际反向 S→Z/H 非零；unit/region 输出对其他 group 的 X/U Jacobian 严格为 0 |
| 最终读出与 block 池化 | 最后一层 partition head 对最终 Z 再读 S；`pool=mean_g(mean_i∈g Z_i)` | [backbone.py:270–293](../src/bc_model/backbone.py#L270-L293) | final Z→final S 非零梯度；不等大小 group 等权而非按 spot 数加权 |
| 两阶段条件化 | baseline 使用独立 base_layers；conditional 以 `LN(Z_base+c_context)` 为种子走独立 transition_layers | [backbone.py:211–222](../src/bc_model/backbone.py#L211-L222), [256–312](../src/bc_model/backbone.py#L295-L351) | baseline 对 c/horizon/mode 精确不变；unknown 不映射为 category 0；未知 horizon 数值被屏蔽；disabled 不产生 conditional |
| 表型/组成/后续状态 | phenotype logits、组成 softmax、program 向量、固定 Q×P program descriptor 点 | [heads.py:110–129](../src/bc_model/heads.py#L110-L129) | 所有 head 输出与反向 finite；distribution 不是未来细胞坐标重建；条件阶段仍使用 baseline 几何，不生成未来邻接 |
| 数量与空间 | `density=softplus(...)`，`counts=density×target_area`；空间摘要须有真实 P | [heads.py:130–138](../src/bc_model/heads.py#L130-L138) | density/area 明确 gating；面积是指定 ROI、不是整个肿瘤；面积单位正确性仍依赖上游校准 |
| 终点特异响应 | 已知条件路径 `MLP_endpoint([pool0,pool1,pool1-pool0])`；无条件时单独 baseline MLP | [heads.py:67–101](../src/bc_model/heads.py#L67-L101) | endpoint 参数及其梯度支持独立；非 observed-post 输入。患者数/样本数不等价，必须使用患者级聚合与 loss |
| 通信变化 | `g(pool1)-g(pool0)`，至少一行同时有有效 π 和 LR 才启用 | [heads.py:21–45](../src/bc_model/heads.py#L21-L45), [139–145](../src/bc_model/heads.py#L139-L145) | 同一个 g 保证相同状态差为 0；缺 LR 不冒充 0；π/LR 有效域不相交禁用。是 block 级计算评分差，不是实测通信或因果效应 |
| 数值/类别监督 | numeric/composition=MSE；phenotype=CE；response=单患者单终点 scalar BCE | [losses.py](../src/bc_model/losses.py), [228–237](../src/bc_model/losses.py#L228-L237) | masks 先筛选再使用标签；masked NaN 不泄漏；response 的 per-unit 向量被拒绝 |
| 分区监督 | 同 group distinct pair 上 `BCE(S_i·S_j, 1[y_i=y_j])` | [losses.py](../src/bc_model/losses.py) | 任意标签和 slot 置换不赋予固定语义；group 独立重命名成立；监督复杂度仍为二次 |
| 患者聚合/响应监督 | `pool_patient=mean_blocks(pool_block)`；一次 scalar BCE | [model.py:49–99](../src/bc_model/model.py#L49-L99) | phase/身份/终点/治疗/时间一致性与 sample 防重已验证；一次 BCE 解析梯度及对各 block 反向已验证；裸标签 Tensor 的身份来源需上游核验 |
| 分布监督 | 三尺度固定 RBF 的 biased MMD，按目标观测维度 mask 模式分子空间计算；修复后 float64 直接差分及累计 | [losses.py（_kernel_mean/_distribution_loss）](../src/bc_model/losses.py) | R1 共同大偏移误差与有限大值 NaN 反向曾被独立复现，修复后原断言及参考梯度比较已通过；仍需要统一 descriptor 尺度 |
| 区域正则 | `L_smooth=mean_edges ||S_i-S_j||²`；`L_ent=-mean ΣSlogS`；`L_occ=mean_groups mean_r(R·mean_i S_ir-1)²` | [losses.py](../src/bc_model/losses.py) | 仅 baseline 最终 physical S；熵最小化鼓励更尖锐分区，弱 occupancy 不是不坍缩保证，也不保证生物学区域 |
| 总损失与防复制 | 正权活跃监督任务的加权和/活跃任务数，再加独立正则；input-valid π 行禁用 composition_base 标签；无任务返回 connected zero | [losses.py](../src/bc_model/losses.py), [125–139](../src/bc_model/losses.py#L125-L139), [275–331](../src/bc_model/losses.py#L275-L331) | 不把 π 当真值供应器；partial guard/masked NaN 通过；connected zero 实际 backward 有效 |

## 3. 临床信息边界与患者级契约

### 3.1 已执行的防泄漏证据

- 以会在读值/遍历时抛错的 targets/target_masks 字典替换正常标签，直接调用 encoder/backbone/heads 的完整预测仍成功且完全一致。
- 令 observed post program 和 response target 为 requires_grad leaf，预测响应/预测 post program 对它们的 autograd 路径为 None。
- 改变全部 post 标签和响应标签不会改变低层模型输出；baseline 对 c/horizon/mode 精确不变。
- 未给任何 targets 时只激活已有空间正则，不生成 post 或 response 伪标签。
- per-unit response 标签向量直接被 scalar patient/endpoint BCE 拒绝。

这些结论意味着**输出不直接读取 observed targets**，不意味着把任意 post 张量放入 X、π、LR、U 后系统能自动识别。

### 3.2 患者 API（已经落盘并通过独立回归）

[model.py:49–87](../src/bc_model/model.py#L49-L87) 的 `BCModel.forward_patient(blocks)` 返回：

```text
{'blocks': list[per-block dict], 'response_logit': scalar,
 'patient_id': str, 'endpoint_id': int, 'aggregation': 'equal_block_mean'}
```

- 只接受一个非空且非 unknown/None/NaN/NA 等占位的 patient_id；拒绝跨 patient、endpoint、condition_id、transition_mode、horizon availability/已知 horizon 不一致。
- 每个 block 必须声明 `metadata['input_phase']=='baseline'`；post/on/unknown/缺失均拒绝患者级聚合。
- 同一聚合内 sample_id 非空且唯一，防止同一块重复计入。若同一样本有多模态 blocks，当前唯一性规则也会拒绝共享 sample_id；上游必须使用明确且可追溯的 block/sample 标识，不能任意改 ID 来掩盖重复。
- representation 先等权跨 block 池化，再输出一个聚合患者响应；block 结果仍包含逐块响应值，**训练者必须使用顶层聚合响应，不能再把逐块响应当独立临床样本**。
- forward_patient 的预测不使用 targets。结构验证会检查 target 是 Tensor；observed values 不进入表示/预测。改变 post/response targets 的干预不改变预测，预测对 target leaves 的梯度为 None。
- 普通 forward 允许 unknown phase 空间探索，但其响应值不能据此宣传为来源已验证的患者临床预测。
- [model.py:90–99](../src/bc_model/model.py#L90-L99) 的 `compute_patient_response_loss(aggregate_output,target,mask)` 已验证恰为一次 scalar BCE；`dL/dlogit = sigmoid(logit)-y`，没有乘以 block/spot 数。mask=False/target=None 返回 connected zero，非法/per-spot target 被拒绝，有效监督对两个 baseline block 都有实际非零梯度。
- helper 仅收到裸 target Tensor，没有标签患者 ID；无法识别一个形状合法但误 join 自其他患者的标量。临床标签 join、患者分割与 loop 去重仍必须上游保证，**接口通过不等于完整数据身份认证**。

### 3.3 仍由上游保证的临床规则

| 风险 | 当前边界 | 所需约束 |
| --- | --- | --- |
| post 来源伪装成 baseline | input_phase 是声明而非认证；π_source/π_kind 为描述性来源文本 | 建立可审计 specimen/timepoint 映射；验证 X、U、LR、π 及预计算 embeddings 的所有输入时间点 |
| 不同患者标签混入/伪 ID | 聚合只能验证给定 patient_id 一致，不能核实实际身份 | 显式 patient mapping；未知身份不用于临床聚合；保留真实 ID 来源 |
| 同患者进入 train/test 两边 | 本审计不验证临床分割流程；smoke 不代表泛化 | 患者级分割；拟合归一化/特征选择/先验估计/图像模型时禁止使用测试患者或 post 信息 |
| 同一响应反复监督 | 单块 loss 只能检查 scalar，无法知道是否在外层重复调用 | 使用患者级输出及一次患者级 response loss；不能训练每个 block/spot 都复制 response 的循环 |
| 训练梯度依赖标签 | 正常监督训练会让 baseline 参数接受 post/response loss 梯度 | 这不是推理泄漏；只有训练集可参与优化，evaluation 必须固定训练后参数且不读测试标签 |
| 把预测当因果干预 | 条件状态由观察性/合成监督学习；cohort 模式允许未知药物 | 不宣称治疗反事实或真实药效；需要临床设计、混杂控制和外部验证 |
| 先验当实测细胞/通信 | π 为估计比例，H 为潜在槽，communication_delta 为网络评分差 | 保留先验来源/置信范围；不称为实测单细胞坐标或实测信号传导 |

## 4. 已执行证据与复现

工作目录 `/data/yat/BC/bc_model`；解释器 `/data/conda/miniconda3/envs/cell2location/bin/python`；CPU、torch threads=2；不需要 pytest。

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:tests \
/data/conda/miniconda3/envs/cell2location/bin/python -m unittest \
  test_math_contract test_gradients test_leakage_regression -q
```

执行时间顺序与证据：

1. 39 数学契约 + 18 实际梯度 + 6 新低层泄漏：`Ran 63 tests in 1.822s`，OK，exit 0。
2. 患者接口落盘后新增 18 项聚合测试：泄漏文件当时合计 24 项，`Ran 24 tests in 0.828s`，OK，exit 0。
3. 再新增 8 项患者 BCE/身份测试：原数学/梯度 + 泄漏 32 项，`Ran 89 tests in 2.577s`，OK，exit 0。
4. **修复前历史失败证据**：R1 的 2 个测试 `Ran 2 tests in 0.091s`，FAILED(failures=2)，exit 1；R3 的 6 个测试 `Ran 6 tests in 0.097s`，4 测试通过，另 2 测试的 10 个非法子用例失败，exit 1。没有 skip/expectedFailure，失败断言未削弱。
5. task-9 首轮修复后，独立全量 `Ran 97 tests in 2.542s`，OK，exit 0。随后源码复核新增 partial composition 质量>1 的第 7 个标签域测试，`Ran 1 test in 0.006s`，4 子用例 FAIL，exit 1。
6. **最终独立验收**：owner 补齐后，全部原样保留的回归 `Ran 98 tests in 2.535s`，OK，exit 0；failures=0、errors=0、skipped=0。执行前后 encoders/backbone/heads/losses/model 五份源码哈希完全一致，排除了此轮执行内并发改写导致的版本混合。本次不是 task-12 的原稿公式验收。

最终源码 SHA256（本轮执行前后相同）：

```text
encoders.py  2a2a54367d64ebe7e6ef05300c851c98f9dc7fc489e62a55b660cb49fda2a343
backbone.py  664adf96bdb54700715e1ab228acc5a5bfe1ef68e62ca513ed3de0b91bed4412
heads.py     d070e802430f04926abf5257ebdfb4415cd8f535bca3226c6d3a0390cc3d9892
losses.py    156f1898fd49f6babb94766a3074c2f84c9070ab9f5b282e21c82b90a0b97313
model.py     5fcc456a190e0970f5d1e659a34b4ec24818173006aa7e1150dbe72d503c1fb0
```

当前 [test_leakage_regression.py](../tests/test_leakage_regression.py) 共 41 项方法：6 低层 + 26 患者前向/监督 + 2 MMD + 7 生物学标签域。全套数学/梯度/泄漏为 98 项方法。R1/R3 专项复跑入口：

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:tests \
/data/conda/miniconda3/envs/cell2location/bin/python -m unittest \
  test_leakage_regression.NumericalLossBoundaryRegressionTests \
  test_leakage_regression.BiologicalTargetDomainRegressionTests -v
```

R1 参考答案使用独立 float64 显式 `(a-b)^2` 和三尺度 RBF 公式，不以同一个生产函数为 oracle；偏移 case 还断言实际输入梯度与参考梯度一致。R3 的 mask/partial composition/anti-copy/signed program 保护会防止修复通过过度拒绝合法标签来掩盖问题。

本审计没有打开真实临床数据、执行 CLI 训练、验证 checkpoint 或声称真实 BRAF 结果；这些由 lead/data QA 独立负责。

## 5. 可扩展性实测与限制

### 5.1 已实现的稀疏/分块边界

- [图构建](../src/bc_model/data/graphs.py#L28-L50) 对每 group 使用 CPU cKDTree；输出稀疏对称边，禁止自环和跨 group 边；不构建 unit 稠密 N×N 距离矩阵。P 被 detach 后作为固定几何，不对坐标邻接反向。
- 零距离不同点会被主动排除，并不补查更远点，因此重复坐标可能得到少于 k 个邻居；这是当前几何规则，应与真实坐标/单位来源一起记录。
- 编码器不构建 N×F×D 特征 token；但输入 X 仍为 dense N×F，scalar value encoder 的 autograd 保存仍随所处理特征数量增长。分块不等于全链路 constant-memory。
- 类型/区域表示分别包含 O(NKD)、O(NK²)、O(NR)、O(BR²)；空间聚合依赖 E 条边，区域图以 sparse A·S 后做每 group Sᵀ(A·S)，避免 dense A。
- group 列表构建会多次扫描 N；图在 CPU 建并传回设备。未进行 whole-slide 或 GPU 吞吐基准，不能从小型 fixture 推断可扩展到任意规模。

### 5.2 确认：pair loss 反向保存仍 O(N²)

对 [losses.py:155–184](../src/bc_model/losses.py#L155-L184) 单 group、R=5，使用 `torch.autograd.graph.saved_tensors_hooks`，按底层 storage 指针去重后累计反向要保存的字节；每个规模都真实 `loss.backward()` 并验证梯度 finite：

| N | 唯一保存 storage 字节 | 保存 storage 数 | loss | backward finite |
| --- | ---: | ---: | ---: | --- |
| 128 | 116,608 | 6 | 0.575197 | 是 |
| 256 | 462,592 | 6 | 0.579395 | 是 |
| 512 | 1,842,688 | 10 | 0.582801 | 是 |
| 1024 | 7,355,392 | 18 | 0.585017 | 是 |

约 `7·N²` 字节量级是该探针的保存 storage 计数，不是完整进程峰值；还未计入主干、优化器及临时矩阵。不能把它当内存上限或精确生产预算。单次 chunk 有界，但所有 chunk 的 BCE/索引相关保存存活至一次 backward，累计仍二次。

最小复现核心：

```python
import torch
from bc_model.losses import _partition_loss
for n in (128, 256, 512, 1024):
    torch.manual_seed(7)
    logits = torch.randn(n, 5, requires_grad=True)
    probabilities = logits.softmax(-1)
    seen = {}
    def pack(tensor):
        storage = tensor.untyped_storage()
        seen[(str(tensor.device), storage.data_ptr())] = storage.nbytes()
        return tensor
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda value: value):
        loss = _partition_loss(probabilities, torch.arange(n) % 4,
                               torch.ones(n, dtype=torch.bool),
                               torch.zeros(n, dtype=torch.long))
    loss.backward()
    print(n, sum(seen.values()), bool(torch.isfinite(logits.grad).all()))
```

处理建议（尚未实现）：限制有监督 unit/pair 数，采样可复现 pair；或对 pair 子损失使用经过验证的 checkpoint/分段 backward。若改目标从全 pair 改为采样，须说明估计方式和权重，不能静默改变测试来迁就内存。

## 6. 本审计未保证的能力

- 原始图像 tiling、训练或冻结的 STAIG provider、端到端外部解卷积、真实患者划分与临床标签 join 不在当前公式实现证明内。
- 程序向量/分布点需固定且一致的 descriptor 语义。统一 registry 现提供已声明 canonical key 的跨数据集固定 ID 与命名空间隔离，但不会自动解析别名、一对多映射或跨模态生物学身份。
- 任意 group 的潜在区域槽仅在当前 block 内可计算；未证明跨患者的区域 slot 有固定相同生物学语义。
- 区域 entropy/occupancy 正则是弱工程约束，不构成聚类正确性或无坍缩的数学保证。
- 低层测试和来源声明不能替代伦理/临床方案、患者身份核验、时间点核验、外部临床验证或治疗效应识别。

## 7. 历史高优先级发现与关闭状态：三项类型公式差异已 CLOSED

lead 在本轮追加核对了原稿的三项明确要求：类型消息有 **sender 丰度 π**、`j≠k` 排除类型自身，以及 type→unit 的 **spot query/key 注意力（π×exp(query-key) 形式）**。本报告的第 2 节描述的是实际代码，不是声称实际代码与尚未完整重述的原稿逐式等价。

**历史结论（task-12 修改前）：三处确实不满足原稿描述，常规数学/梯度回归会漏过。当前关闭结论：task-12 修复后，6 项独立 oracle 和 150 项现有回归通过，三项指定差异均已 CLOSED。** 以下表格与旧探针仅保留历史发现及测试盲点；最终公式、数值证据与版本见第 2、8 节。不能据此扩张为整个原稿已全面实现。

| 原稿要求（lead 指明） | 修改前实现（历史行号） | 修改前实测证据 | 最小回归设计 |
| --- | --- | --- | --- |
| sender π 显式参与 type→type 消息 | [backbone.py:108–112](../src/bc_model/backbone.py#L108-L112) 是 `softmax(QKᵀ/√D + LR) @ V(H)`，message 中不读取 π；π 只在更早 H 初始化和更晚类型汇总进入 | 固定 H、改变 π=[1,0,0]→[0,1,0]，type_out 投影前 message 最大变化 **0.0** | 固定 H/attention 参数，按冻结公式手算 sender π 加权消息；改变发送者丰度必须改变相应接收消息。不要从初始化 H 再算起，否则 π_embedding 会掩盖该缺项 |
| type 消息只含 `j≠k`，自身信息通过 residual 保留 | [backbone.py:108–120](../src/bc_model/backbone.py#L108-L120) 的 softmax 未屏蔽对角 | Q=K=0、V=I、H 为三个 one-hot，recipient k 的消息中自身坐标 `message[k,k]` 为 **0.333333343**，不是 0 | 捕获 type_out **之前/残差之前** 的消息。均匀 QK、one-hot V 时逐 recipient 自身坐标应为 0。不要检查最终 H，因为 residual 本来就应含自身状态 |
| type→unit 包含 π×exp(spot query · type key) 的 query-dependent 注意力 | [backbone.py:121–123](../src/bc_model/backbone.py#L121-L123) 只有 `sum_k π_k H_k` 然后线性投影，没有 spot query/key | 固定 H/π，改变 Z，type_to_unit 投影前 summary 最大变化 **0.0**；`autograd(summary,Z)=None` | 固定 H/π，在非退化权重下 summary 对 spot Z 应有非零梯度，并与 π×exp(q·k) 归一化手算值一致。不要检查最终 Z，因为直接 residual 变化会产生假通过 |

附加事实：同一探针里改变 π 仍让 type→unit summary 变化 **2.255583763**。所以既有“π→最终 Z 梯度非零”会通过，却不能证明 sender 丰度进入类型消息；同样，S→Z/H 非零只证明层级回流，不能证明上述局部消息公式。

### 7.1 历史固定 H 探针（task-12 修改前版本）

以下旧探针在 task-12 前执行，exit code 0，输出如上；它是历史缺项证据，不是新版本验收测试。尤其其中 one-hot π 的 query 部分在正确新公式下也应不依赖 Z，不能据其零梯度误判未修复。最终 query 验收改用 π=[0.2,0.3,0.5]，并比较独立解析梯度（第 8 节）。没有修改任何实现文件。

```python
import torch
from bc_model.schemas import ModelConfig
from bc_model.backbone import _HierarchyLayer

torch.manual_seed(808)
layer = _HierarchyLayer(ModelConfig(d_model=4, n_cell_types=3,
                                   n_regions=2, dropout=0.)).eval()
with torch.no_grad():
    layer.type_q.weight.zero_()
    layer.type_k.weight.zero_()
    layer.type_v.weight.copy_(torch.eye(4))
h = torch.zeros(1, 3, 4)
h[0, :, :3] = torch.eye(3)
edges = torch.empty((2, 0), dtype=torch.long)
groups = [torch.tensor([0])]
messages, summaries = [], []
first = layer.type_out.register_forward_pre_hook(lambda _, a: messages.append(a[0]))
second = layer.type_to_unit.register_forward_pre_hook(lambda _, a: summaries.append(a[0]))
def run(z, pi):
    return layer(z, h, edges, groups, False, None, pi, torch.ones(1), None, None)
z0 = torch.tensor([[.2, -.4, .7, 1.1]], requires_grad=True)
pi0, pi1 = torch.tensor([[1., 0., 0.]]), torch.tensor([[0., 1., 0.]])
run(z0, pi0)
run(z0, pi1)
z1 = torch.tensor([[1.7, -2., .1, .3]], requires_grad=True)
run(z1, pi0)
print('sender-pi message delta', (messages[0] - messages[1]).abs().max().item())
print('self coordinates', [messages[0][0, k, k].item() for k in range(3)])
print('query-Z summary delta', (summaries[0] - summaries[2]).abs().max().item())
print('query-Z gradient', torch.autograd.grad(
    (summaries[2] * torch.tensor([[1., 2., 3., 4.]])).sum(), z1, allow_unused=True)[0])
first.remove()
second.remove()
```

### 7.2 历史验收设计要求（现已落实指定三式）

- 必须确认 sender π 是 softmax 归一化内的 prior、归一化外的消息幅度，还是两者同时使用；三者一般不等价，不能猜一套公式写入实现。
- 确认 `j≠k` 后单一有效类型/零邻居应得到零消息还是指定 fallback；residual 应保留本身，不能对全 `-Inf` logits 做普通 softmax 导致 NaN。
- 确认 query-key 的维度/scale、π=0 的支持集和无有效类型时的旁路，再用小张量解析 oracle 检查注意力权重和消息，不只检查输出随输入变化。
- 当时的永久回归未覆盖三条原稿公式；现在已有开发者的 21 项手算测试，并另有 math-qa 独立执行的 6 项 oracle/forward-hook 测试，三项指定差异已完成验收（第 8 节）。

### 7.3 task-12 开始时的交接与仍保留的近似

历史交接时，task-8 的 98 项证据属于 task-12 修改前版本。现已等待 task-12 完成并固定源码哈希，完成独立重跑；sender π、非 self 类型消息、π-weighted spot-query attention 已验收关闭。保留的 type_out/type_to_unit pre-hook 同时证明新公式处于实际 forward 路径，而非未使用的 helper。

另有两项不能被 task-12 的三处局部修复自动消除的原稿近似：

- **条件注入位置**：当前已读实现只在 transition seed 注入 context，再由状态隐式传入后续层；不是原稿描述的每层显式 condition gate。对应当前阶段入口 [backbone.py:295–351](../src/bc_model/backbone.py#L295-L351)。baseline 条件独立与 transition 对条件有响应的测试并不能证明每层显式门控存在。
- **特征编码近似**：当前 [FeatureEncoder](../src/bc_model/encoders.py#L72-L101) 是 measured-presence + modality scalar MLP + canonical embedding 的矩阵聚合，避免 N×F×D 激活；不是对原稿所有逐 feature 交互公式的逐项实现。特征顺序不变、缺失语义与梯度正确不能替代原稿逐式等价证明。

主干负责人明确 task-12 的 scope 不包括上述全部扩展。因此当前 sender/self/query 测试通过只能关闭这三项指定差异；条件逐层显式门控及完整逐特征公式仍未实现，不能称整个模型已全面逐式复现原稿。


## 8. 最终独立复验与迁移交接（2026-12-04）

### 8.1 task-12：三项公式差异全部 CLOSED

math-qa 未修改主干或开发者测试；在稳定版源码上额外执行 **6 项内存内 unittest oracle，0.106 秒，全部通过**。这些期望值来自显式循环求和、标量 exp 及解析 softmax 导数，不调用生产 helper 生成 oracle；hooks 验证真实 forward 消息/汇总使用了相同公式。

- 固定 H 为三个 one-hot，Q=K=0、V=I、π=[0.2,0.3,0.5]。`sigmoid(g)=0.5`，`ε=1e-8`；消息矩阵前三维为：

```text
[[0,                  0.18749999765625,    0.31249999609375],
 [0.14285714081632656, 0,                   0.3571428520408164],
 [0.19999999600000007, 0.2999999940000001,  0]]
```

- 与逐 receiver/sender 手工求和一致；消息自身坐标最大绝对值 **0.0**。在 π_sender=0 时扰动该 sender 的 H，其他 recipient 消息不变，sender 梯度最大绝对值 **0.0**。
- Mixed-π query：Q_z=K_h=I，z=[1,-1,0.5,0]。独立归一化 `π_j exp(z_j)` 得 α=[0.3677376988471655, 0.07465182844539198, 0.5576104727074425]；与实际 summary 一致。
- 对 summary 的 value 权重 w=[2,-1,3,0]，解析 `∂L/∂z_j=α_j(w_j-Σαw)` 为 [-0.12269751726478947, -0.24886344021336518, 0.371560957478155, 0]，与 autograd 一致。**不是 one-hot π 的退化零梯度测试。**
- 实际 forward 中改变 z 的第一个分量，type_to_unit 投影前 summary 最大变化 **0.5735680695984927**，其 Z 梯度最大绝对值 **0.43134818175060025**，证明 query 路径真实使用。
- 方向 LR：只设 public LR[sender=1,receiver=0]=log(3)，observed logit bias=0、LR scale=1，recipient0 的 sender1 分量增量为 **0.09374999882812499**，等于 `.3×(.75-.5)/(.8+1e-8)`；修改 LR 对角不改变消息。
- K=1 无其他 sender 和 all-zero π 行均得到有限零消息/汇总。

6 项 oracle 名称：

```text
test_sender_weighting_self_exclusion_and_actual_forward_message
test_zero_sender_has_zero_effect_and_zero_gradient
test_mixed_pi_query_matches_hand_weights_and_analytic_gradient
test_query_readout_is_used_in_forward_not_only_in_a_helper
test_directional_lr_uses_sender_receiver_orientation
test_single_type_and_all_zero_pi_have_safe_zero_messages
```

### 8.2 task-14：registry 与患者/物理分组问题全部复验关闭

[独立 registry 审查](../tests/test_registry_audit.py) 31 项原断言复跑：**31 tests / 0.961s / OK，0 failure/error/skip**，执行前后 registry、H5AD、schema、model 哈希一致。没有运行真实主干来测试模型 registry 守卫：该组测试使用 probe backbone/heads，只检查守卫先于计算执行。

- 同一 canonical key 在共享 registry 中保持相同整数；RNA/蛋白命名空间不碰撞；未知特征（包括全部未测的已选列）拒绝，不映射到 0，不在推理时 refit。
- 等长不同 registry 的最小反例仍说明范围校验不足：A=[RNA:G1,RNA:G2]、B=[RNA:G2,RNA:G3]，G2 分别映射到 1/0，二者都在 n_features=2 范围内。当前 [模型守卫](../src/bc_model/model.py#L14-L43) 要求实际 registry 对象、配置 SHA/长度匹配、block metadata 匹配，并重算 canonical key→ID；异 registry 及伪造 matching SHA 但 ID 错位都在计算前被拒绝。配置 SHA roundtrip 已测，未在本审计声称实际 checkpoint 迁移/加载全链路已验证。
- 原先 partial/placeholder patient 的 7 个失败子用例已关闭：同一 sample 任一患者 ID 缺失/占位时，不借其他行填身份，返回 unknown/unverified；不同非空患者仍拒绝。`patient_mapping_basis` 明确是 **within-source sample rows only; not external clinical crosswalk**，不是外部临床来源认证。
- 原先 4 个物理分组失败已关闭：组合所有可用 slide_ID_numeric / Run_Tissue_name / spatial_group_id / fov，而非择一；无 fov 时仍保留已知 slide/run 范围。旧反例曾产生 4/4 跨 slide 稀疏边；新原断言验证组与图均不跨已知父范围。
- `train_only` 和 SHA 不能证明真实训练/测试 split 或生物学 canonical 映射。registry 拒绝映射对象/未知 key，但将显式注册的字符串视为 opaque key；不会替用户解析别名/一对多。低层 FeatureEncoder/ObservationBlock 调用仍由调用者保证词表语义；临床身份/时点/标签 join 仍需上游验证。

### 8.3 最终回归、版本与剩余风险

工作目录 `/data/yat/BC/bc_model`：

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:tests \
/data/conda/miniconda3/envs/cell2location/bin/python -m unittest \
  test_math_contract test_gradients test_leakage_regression \
  test_type_messages test_registry_audit -q
```

math-qa 实际执行：**150 tests / 3.691s / OK，failures=0、errors=0、skipped=0**。150 项包含原 98 项数学/梯度/泄漏、21 项开发者类型公式回归及 31 项 registry 审查；此外还有本节上述 6 项独立 oracle，未把它们冒充已落盘的永久测试文件。源码执行前后逐文件 SHA256 完全一致：

```text
encoders.py         2a2a54367d64ebe7e6ef05300c851c98f9dc7fc489e62a55b660cb49fda2a343
backbone.py         2de5ff24171703f5394f90bb50a7c32c13f1fcbad3edfb590893e05f995cfcda
heads.py            d070e802430f04926abf5257ebdfb4415cd8f535bca3226c6d3a0390cc3d9892
losses.py           156f1898fd49f6babb94766a3074c2f84c9070ab9f5b282e21c82b90a0b97313
model.py            530a08b0dd4c709f7c6c19d1e4cca09b657503014710f98a0a2a6f685a4d9071
schemas.py          9bdd4ab529c407a573ccd3839d62838f4e89626f33bff858aea18c887ad364fb
feature_registry.py 4f2906cd914afc3e5f18c681ae8ebab5e83e084472b1ef009ee949594794c8c4
data/h5ad.py        2e0db34d7ad614d740c87b8d17be114bbbaf49efaf381c9b30df20d56cdac130
```

**最终风险判断：本轮已复现并交办的数值缺陷、三项类型公式差异、registry 错位守卫缺口及患者/物理分组缺陷均已复验关闭；当前选择的 150+6 项检查没有未关闭失败。仍有两项明确的原稿功能偏差：条件不是每层显式 gate、FeatureEncoder 仍是 scalar/presence 聚合近似。它们并未因测试通过而消失，不得宣称原稿全面逐式实现。**

其他仍保留的限制：pair-loss 反向存储 O(N²)、保守 anti-copy ablation 策略、来源声明不等于临床认证、未验证真实临床性能/因果性及跨版本 checkpoint 兼容。task-12 引入/替换参数，旧 prototype checkpoint 需要重新生成或经明确迁移验证；最终全量训练、commit、checkpoint 与迁移由 lead 负责。本次文档更新后 math-qa 停止写入。
