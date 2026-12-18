# 归档｜BC 三任务协议 v1：实现范围与使用边界

> 仅用于复现既有清单与历史结果。新研究请使用[现行科学任务协议](TASK_PROTOCOL.md)。旧能力、冻结清单、分区和标签不自动迁移。

## 本轮确定与尚未确定

- 固定 A（空间／微环境）、B（患者前后分布）、C（基线临床响应）三任务；完整来源归属与三种待选划分见 [TASK_SOURCE_CATALOG.md](TASK_SOURCE_CATALOG.md)。
- [task_sources_v1.json](../configs/task_sources_v1.json) 登记 19 个正式目录，包含派生／混存来源去重说明。candidate/exploratory 不代表已经适配、质控通过或可以直接训练。
- [task_models_v1.json](../configs/task_models_v1.json) 登记 13 个基线、STAIG、自有模型及 STAIG 融合模式；输出能力不是执行器，也不是已经运行的证明。
- [task_protocol_draft_v1.json](../configs/task_protocol_draft_v1.json) 故意没有真实患者记录或 train/validation/test 分配。用户选定方案后，再审计具体名单、选择指标、参数、特征和预处理，生成新的版本化协议；禁止把此空草案称为已冻结实验。
- 沿用非 main 分支 `feature/spatial-remodeling-metrics`；不改网络层、损失、优化器、旧划分器或现有训练配置。

## 新入口不是隐式训练包装器

[task_protocol_v1.py](../src/bc_model/task_protocol_v1.py) 与 [task_cli_v1.py](../src/bc_model/task_cli_v1.py) 提供独立协议层。校验／冻结／路由／运行计划不读取患者矩阵、不训练模型、不运行外部基线、不打开医院标签。

**旧 `virtual_cli`、`basic_cli`、STAIG 实验入口仍按旧契约工作，不能假定它们已自动套用新协议。** 真正执行前，调用方还须将计划中全局患者／样本／分区映射到现有训练 manifest，核对数据和特征摘要，确认只载入指定分区。现有模型 manifest 不接受随意加入的新协议字段，不能直接把协议 JSON 塞给旧训练器。当前登记不等于全部来源适配或多基线端到端 benchmark 已完成。

**当前实际医院外评入口尚未接通。** 来源清单将医院三任务全部保留为 unavailable，真实医院记录不能通过可用性校验；冻结摘要还绑定来源清单，不能在冻结后悄悄更改标签可用性。后续需单独实现外评清单，绑定既有训练／模型／预处理／指标锁的摘要，再在授权外评阶段核定医院任务和标签；不得为此提前读标签，或修改旧锁后重新训练选模。泛化的 external 计划接口只能处理已登记且具备证据的外部记录，不代表当前医院数据已经可评估。

当前 v1 路由对所有 `available` 输入要求 `phase=baseline`。来源清单中的术后／时相未知 A 描述性候选仍是登记范围，不代表此入口已支持：不能为通过校验而虚标 baseline，须留作后续单列扩展。B 的随访只登记为独立 target。多来源冻结要求 `policy.overlap_audit_status="audited"`，这仍是审核声明而非身份认证。

能力级别分为 native、extension、unavailable；未经输入审核的计划不是可执行许可。空间域、细胞组成和表达超分辨是不同 A 子输出，不能用一种替代另一种。BCModel 的输出也只在对应监督／特征覆盖得到验证后可解释；未经训练的响应头不可作为有效疗效预测。

## 必须保留的隔离规则

1. 同一全局患者所有时点、模态、FOV／ROI、派生记录及 A/B/C 任务在同一外层折中分区一致。不同折允许轮换，但每折重新拟合，禁止把已见该折测试患者的权重作为预训练起点。
2. `patient_key` 与 `identity_evidence` 是经审计的声明，代码不能证明真实身份。未知身份保留为空，按来源或关联来源组隔离，不从样本名、目录或细胞条码伪造患者。
3. 两来源是否重叠必须审核，`isolation_group` 命名空间并非独立性证明。无法确认时整体隔离／排除相关比较，不声称独立患者泛化。
4. B 的基线与随访配对要有患者和同器官证据；不要求逐细胞匹配，但不因此声称同病灶、坐标配准或因果效应。C 只使用 baseline 输入，响应只作为目标／评估标签。
5. 医院 `hospital_tnbc_40` / `TNBC_hospital_40` 始终 external。禁止训练、预训练、特征选择、预处理拟合、调参、校准、阈值选择；任务适用性仍未知。封存集不是用于选择方案的交叉验证来源。
6. 特征／预处理／STAIG 编码器等拟合只使用规定训练患者；验证用于预定选择，测试不用于拟合或选模。无标签测试切片参与联合整合也属于传导式，必须单列，不能冒充冻结归纳式测试。医院不参与该开发流程。
7. 同任务和输出使用事前固定的共同测试集合。冻结时，所有 `split=test` 且该任务 `available` 的记录，必须进入 `common_test`，或进入显式 `common_exclusions`（A/B/C 各为 `[{"record_id":"...","reason":"..."}]`）。共同集和排除集互斥、合计覆盖完整合格候选集合；不写排除项时默认不得遗漏。计划披露完整候选和排除理由。模型不支持某记录时报告 unavailable，不静默删掉难样本重算更有利的分数；额外适用范围另外报告。B 的共同分布比较不能混合 RNA 与蛋白模态；应分开注册和报告，不把跨模态当同一种测量。
8. SHA256 冻结用于检测协议、数据来源登记和能力声明的意外变更，不是密码签名、访问控制或真实身份认证。手工重写并重新计算摘要不等于获得新的实验授权。

## 切分方案的具体候选池（不是实际分配）

- HCC 同器官 10 名公开去标识 code：70、71、72、73、74、76、79、83、85、86。code 84 / raw 85567 是跨器官对，不进入 B 的共同队列。来源：[conditions.tsv](/data/yat/BC/hcc_spacial_multimodal_input/conditions.tsv#L1-L23) 与 [同器官审计](/data/yat/BC/output/output_cscc_try2/visium_observed/README.md#L15-L17)。为便于首轮 B/C 一致比较，可先共用 10 人；第 11 人仅在预先规定的额外 C 分析中考虑，不临时补入有利数据。
- 乳腺空间 6 个患者／样本键：1142243F、1160920F、CID4290、CID4465、CID44971、CID4535。包含 TNBC 与 ER，不能把全部 6 人称为 TNBC。来源：[conditions.tsv](/data/yat/BC/tnbc_4739739_input/conditions.tsv#L1-L7)。
- GSE338696 的 BL/T1 候选标签 TAR104、TAR043、TAR048；仍须核完整配对和 QC。3 人不适合可靠调参，固定参数 2 训 1 测只能探索，不能声称有稳定独立验证集。来源：[补充审计](/data/yat/BC/BC_10datasets_algorithm_compatibility_audit.md#L320-L324)。
- GSE249568 只有 1 人，前／后 ROI 不能分别当训练／测试患者。

每个任务／研究单独评估时也须声明完整实验范围。若以后联合多来源／多任务训练，需要一个包含全部来源的外层 fold 清单，而不是把各研究独立跑过的权重拼起来声称从未见测试患者。HCC／乳腺既有测试已被查看，更换划分不使其重新成为盲测。

## “跑通”对正式参数的影响

- 只读推理：独立进程、`eval` / 无梯度，禁止保存回原检查点；不更新正式参数。
- 合成／小样本训练冒烟：新实例中的权重和优化器状态**会更新**，这是验证反向传播的必要部分；只允许保存到全新隔离目录，不覆盖或恢复进正式实验。它不等于正式模型被训练，也不能据此声称真实数据预测性能。
- 安装依赖不直接改 `.pt` 参数，但可能改变未来运行行为，因此记录版本。本轮补包采用冻结已有版本的约束，实际差异见验证目录的环境报告。
- 资源仍需隔离：本轮回归禁用 GPU 并限制 CPU 线程。以文件摘要核对既有源码／配置／检查点，仍不把这些检查夸大为对所有外部文件或未来运行的保证。

## 验证与产出位置

本轮测试、环境差异和旧文件摘要记录在 [隔离验证目录](/data/yat/BC/output_base/task_protocol_20261208_session/)。原始数据和医院数据不在本轮训练范围内。合成模型回归能验证前向、反向、保存、拒绝覆盖和随访标签不进前向；不能替代真实数据上的性能或临床验证。

最终命令与通过／跳过情况以该目录中的验收记录为准，不把依赖缺失的测试记为通过。

## 已核对的命令行用法

在 `/home/yat/BC_model` 工作目录下，直接运行脚本可避免包级 `__init__` 导入训练依赖：

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
/data/conda/miniconda3/envs/yat_bc/bin/python -B src/bc_model/task_cli_v1.py validate \
  --manifest configs/task_protocol_draft_v1.json \
  --catalog configs/task_sources_v1.json --models configs/task_models_v1.json

/data/conda/miniconda3/envs/yat_bc/bin/python -B src/bc_model/task_cli_v1.py route \
  --models configs/task_models_v1.json --model Tangram \
  --task A --output-kind spatial_domains
```

第二条应返回 `unavailable`，不是运行错误或偷偷替换模型。`route` 的成功退出仅表示查询完成。

用户选定名单并完成审核后，`freeze --manifest <明确分配的草案> --catalog ... --models ...` 才输出带摘要的 JSON；当前空草案会以状态码 2 拒绝。命令只输出 stdout、不写文件；如保存，必须使用新文件并启用拒绝覆盖机制。不要把重新计算摘要当成继续实验的授权。

`plan` 需要已冻结协议、相同 catalog/models、`--model`、`--task`、`--output-kind` 以及显式 `--evaluation-mode inductive` 或 `transductive`。默认使用冻结的共同测试集；外部评估需 `--scope external --external-record-id <预登记ID>`。结果始终 `executes_model=false`、`input_audit_status=pending_input_audit`。即使使用 transductive 标记，本入口也不授权对测试／医院数据拟合；真正传导式方案需另行预注册，不属于本版运行器。

`authorize` 提供前置操作范围检查：拟合只允许 train，选模／校准／阈值限 train/validation；监督训练 `model_fit`、选模、校准、阈值操作须显式提供任务，并检查每条输入的任务可用性。无监督预训练／特征或预处理拟合可不提供临床任务，但若显式提供则不可忽略其可用性。测试评估必须匹配冻结共同清单。它不是执行权限系统、不是全部训练器校验的替代，也不启动任何操作。
