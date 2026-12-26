# 统一离线评测｜基线、自研模型和消融共用

**后续比较以 `benchmark.py score` 的报告为准。** 不接受手填指标，不按模型名字分配计分器。训练器只输出留出预测和运行记录；评价侧单独保管真值。模型选择、阈值优化和预处理拟合必须在相应训练侧完成。评分器不加载网络、权重或训练数据，不调用训练命令。临床与历史数据使用权限由项目另行审核。

## 立即验证

Python 3.10+，NumPy 和 SciPy。源码目录直接执行，不必安装训练项目；`bc-benchmark`（整包安装后）、`python model.py benchmark` 和下列入口调用同一个 `main`。旧 `model.py evaluate` 只是恢复工程 smoke，`tasks status` 只看历史口径的汇总，导表程序不负责重新计分。

```bash
python -I -B benchmark.py --help
python -I -B tools/demo_offline_benchmark.py benchmark.py /path/to/new_demo
# 可选：制作不含模型、权重、病例或训练环境的独立 Python 包
python -I -B tools/build_offline_benchmark.py bc-benchmark.pyz
python -I -B tools/demo_offline_benchmark.py bc-benchmark.pyz /path/to/another_demo
```

演示生成合成数据，并通过四次进程调用跑通冻结、两个提交和计分，不能作为性能实验。随交付提供的 `bc-benchmark.pyz` 可直接替代命令中的 `benchmark.py`，无需源码目录。若采用源码版，建议直接在 lqh `/home/yat/BC_model` 使用 `/data/conda/miniconda3/envs/yat_bc/bin/python`。

## 操作顺序

1. 评价侧先审核数据使用范围和独立实体划分，预定任务、终点、时间窗、预算、方法、参照与预处理规则。一个协议一个设计。按稳定顺序冻结名册，记录命令返回的 `sha256` 作为 `LOCK`。模型方只拿设计、任务所需的外折键和对应训练侧资料，不拿评价侧真值文件。
2. 每个方法完成折外预测后，用其真实的代码、配置、训练成员和状态摘要生成回执。每种方法各交一份预测，分别记录命令回传的 SHA-256，在评价时从独立留存的回执传入，不在计分时重新信任提交者声明的摘要。
3. 评价侧一次提交全部方法。以下为命令模板，路径和摘要用实际值替换。每次写新文件，已有输出拒绝覆盖。

```bash
python -I -B benchmark.py freeze --spec spec.json --roster roster.json --out plan.json
python -I -B benchmark.py submit --plan plan.json --lock "$LOCK" --method baseline --rows baseline.rows.json --trace baseline.trace.json --out baseline.json
python -I -B benchmark.py submit --plan plan.json --lock "$LOCK" --method ours --rows ours.rows.json --trace ours.trace.json --out ours.json
python -I -B benchmark.py score --plan plan.json --lock "$LOCK" --roster roster.json \
  --pred baseline.json --pred-sha256 "$BASE_SHA" --pred ours.json --pred-sha256 "$OURS_SHA" --out report.json
```

### 数据契约

- `spec.json`：`task, source, window, endpoint, unit, budget, methods, reference`。方法名列表至少两个；`reference` 必须为其中之一。`fit_policy` 可按方法预设为 `outer_train`（默认）或 `no_fit`（不估计参数的规则，如原值不变）。协议锁绑定整个设计和真值名册文件字节摘要。预算描述须包含可见模态、时间、候选数及选择规则。真实条件不同不混排。
- `roster.json`：数组，每人恰好一条 `{patient,fold,target,reason}`；键为非空字符串。仅评价侧持有。真值缺失须为 `null` 且说明原因；可测时 `reason=null`。至少两个可评折，禁止按行号猜患者，患者键需预先解决跨模态和跨时相重复。
- `*.rows.json`：每名合格患者一条 `{patient,fold,value,reason}`，不能含真值、训练损失或自算分数。正常时 `reason=null`，失败也不得删行，填 `value=null` 和非空原因；不可测患者不应出现在预测里。患者、视野、细胞允许重排，不能错折、重复或漏报。
- `*.trace.json`：`{design_sha256,method,code_sha256,config_sha256,folds}`。其中 `folds` 为数组，每项 `{fold,train_patients,state_sha256}`。逐折必须恰好等于共同合格患者减本折患者；无拟合规则须为 `[]` 和 `null`。状态摘要指该折实际使用的权重及预处理状态的可追溯归档摘要，代码和配置也应以实际归档计算。所有摘要为小写 64 位十六进制。回执在打包与评价时分别校验。不提供真实状态、使用外部患者或辅助队列的训练方案不得假装符合本协议，应先扩展并审核设计。
- 提交物包含训练成员，和名册一样只能留在授权环境。汇总输出不含患者键、失败原因明细、逐人差值和单折成绩。`declared_folds_checked` 只说明声明与名册相符；`training_provenance_verified=false` 表示工具没有独立复查模型实际读取的记录和权重。不能把任意声明或改名后的来源当作授权。

### 按科学任务路由，不按模型路由

| 任务标识 | 预测 | 统一统计 |
|---|---|---|
| `treatment_remodeling` | 同单位的随访绝对密度标量，真值非负；不把变化量、蛋白均值或隐变量改名提交 | 患者等权 MAE、RMSE、负预测计数，不截断 |
| `remodeling_assisted_response` | 同来源、同终点的阳性概率 `[0,1]`，真值 0/1 | 对数损失、Brier、AUROC、AP、校准偏差及类别人数；只有对数损失裁剪到 `[1e-7,1−1e-7]` |
| `spatial_ecology` | 逐视野真实类别空间中的整数预测，不接受匿名聚类编号替代语义类别 | `metric=patient_macro_f1` 或 `field_patient_jsd`，另指定 `n_classes` |

空间任务的 `target` 与 `value` 是视野对象数组：`{field,cells,labels}`，其中 `cells` 是该视野的唯一字符串键数组，`labels` 与其等长，从 0 编号。JSD 仅在评价方 `target` 中额外放 `neighbors`：每中心 8 个不重复、非自身的视野内索引，按真值 `cells` 顺序从 0 编号。预测方不能提交图替换真值。宏 F1 按患者内所有细胞真值或预测出现的类别并集计算，再按患者等权；混淆矩阵及全细胞宏 F1 仅辅助。JSD 用同图上的类别频率、以 2 为底，不取平方根，依次按中心、视野和患者等权。

同一任务中每个完整方法与预定参照按患者配对。改善为正表示更好；以固定名册顺序、种子 20261218、有放回 5,000 次的分位区间，不涵盖重训波动。报告缺失、失败及删一人均值范围。方法一旦出现失败就不出其全队列分数；参照失败则整组无比较，不偷换参照。状态码 0 表示报告写入成功，不代表全部方法成功，须核查 `reference_complete` 和 `failures`。

### 自研模型的边界

普通患者联合模型与弱监督验证模型的响应输出可在产生预测的一侧调用 `bc_model.offline_benchmark.response_row(result, patient=..., fold=..., source=..., endpoint=..., mode=..., condition=...)`。默认 `mode='disabled'`、`condition=None`；有条件的输出必须显式传入匹配条件。核对身份、来源、终点、阶段和可用性后只保留概率，模型不可用不会填零。`fold` 来自该次外折运行记录，不从文件顺序或 `validation` 字样推断。弱监督接口仍限原验证范围。

当前自研模型没有经验证的命名核心区 CD8 T 密度输出。必须先实现同单位、训练折内拟合的读出，再按相同格式提交。七类注释也须有明确语义映射。旧 38 通道均值为单独冻结的历史诊断，不接入标量密度入口。新入口不替代训练、授权与上游泄漏审计。

## 冻结试点只读回放

```bash
# 仅限已授权的 lqh 评测环境，输出文件不能已存在
python -I -B benchmark.py replay-tonic --out /path/to/new_replay.json
```

回放固定读取 `tonic_density_tech_v4` 与 `tonic_niche_v5` 在 lqh 项目数据盘中的锁定汇总、测量名册和折外预测，不加载训练脚本、原始细胞表或权重。核查锁和身份序列后，用相同患者计分逻辑核对 20 项 MAE、RMSE、负预测以及 v5 的 9 组和 v4 的 6 组配对统计，容差 `1e-12`。23 名候选，12 名共同可测，未使用治疗臂。此回放不接受新提交、不改冻结清单。新模型比较需另行授权并使用新版本设计。通用入口继续拒绝已知封存来源及 TONIC 临床数据，所有输出均非正式临床验证。
