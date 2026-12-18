# 联合训练开发入口｜工程组件与历史试训

> 现行研究设计见[科学任务协议](TASK_PROTOCOL.md)。本训练器仅提供 `--objective masked_reconstruction`（掩码重建）、`--objective expression_moments`（表达矩）、`--objective direct_response`（直接响应）及 `joint`（联合工程试验），不是空间重塑或临床增量验证器。分别使用 `--weight-masked-reconstruction`、`--weight-expression-moments`、`--weight-direct-response`；可选 `--weak-response` 仅用于直接响应。新摘要和验证报告采用工程目标全名。下文保留旧版复现记录，旧清单、训练账本、随机种子与检查点绑定键不改写。

## 早期工程目标与本版边界

用户已批准一个共享表征主干、药物条件转移及多任务输出头的总体模型。治疗后预测限定为**基线位置上的表达／状态**与**患者级治疗后分布**，不声称生成真实新切片、细胞迁移或未经配准的逐位置真值。

本版以新增模块实现，不覆盖旧训练器／检查点：
- [joint_model.py](../src/bc_model/joint_model.py)：只有一个 VirtualBCModel；A decoder直接使用其共享core。
- [joint_data.py](../src/bc_model/joint_data.py)：元数据分区投影、载荷访问日志、训练集独占词表／标准化、B/C真实监督组。
- [joint_split.py](../src/bc_model/joint_split.py)：大队列固定70/15/15、小队列患者／隔离组留一，医院封存。
- [joint_training.py](../src/bc_model/joint_training.py)：一个AdamW，A/B/C任务联合更新、来源／患者／上下文均衡调度、实际监督覆盖与严格检查点绑定。
- [joint_reporting.py](../src/bc_model/joint_reporting.py)：分来源验证数值、图像、同口径宏／微汇总；不同终点、模态、单位、数值尺度不混算。
- [joint_cli.py](../src/bc_model/joint_cli.py)：plan与fit；**未提供自动测试集或医院评估命令**。
- [prepare_joint_public.py](../tools/prepare_joint_public.py)：固定规则的公开数据小块适配，不拟合全局参数、不执行旧实验脚本。

A是掩码重建目标，可覆盖baseline/on/post/unknown的训练表征记录；不会为了过接口伪标baseline。空间输出是latent slots，不是已验证病理区域。B汇总同患者、同模态／单位、具有同器官证据的前后分布，非逐ROI配对；C每患者／终点一次真实标签损失，pCR和HCC原始Response分开。

## 当前明确没有完成或不能声称的能力

- 当前固定epoch／最大成功step开发训练，**无自动早停、自动超参搜索或完整嵌套CV执行器**。生成了各折计划，不等于已训练完所有折。
- 本轮没有完整STAIG依赖链／真实STAIG融合训练。
- 当前适配8个公开来源的小块，不是全部18个公开来源或其全量观测。其余来源仍有适配／映射／完整性等限制，见清单coverage。
- 特征仍使用source-local键，不声称完成跨研究HGNC统一；源顺序前128特征、首轮再限64只是技术试训预算，不是正式临床特征选择。
- 初步A数值是重建误差；尚未接入TNBC Classification等可靠域标签的独立ARI/NMI验证。未验证latent slots的病理语义。
- 均值／方差分布监督不训练表达不确定性头；std不能当可信区间。缺细胞类型／区域状态监督时，组成或命名区域输出不可用。
- 疗后空间几何、免疫重塑类型分类、将重塑指标作为pCR的忠实解释，以及可信的不同用药pCR排序，**不能由本轮成功训练推出**；后续推理／解释接口必须绑定相应监督与数据支持，不能暴露随机头或作临床推荐。
- 当前没有执行原生基线训练。task_mode=A/B/C会限制其他任务数据，但单凭该开关**不能证明已与某基线严格同数据**：仍需预注册相同患者、样本、模态、标签、端点、预处理与外部资源预算，并比较实际访问日志。联合全资源开发与原生基线不可混称公平同预算对照。
- 医院数据仍封存；可在冻结后对自有模型和适用基线共用独立外评清单，不允许开发期间查看医院结果再调整。

## 真实静态清单与固定划分

运行根目录：[joint_dev_20261208_v1](/data/yat/BC/output/output_1st_full_1208/joint_dev_20261208_v1/)。

最终公开输入：[full_manifest_complete.json](/data/yat/BC/output/output_1st_full_1208/joint_dev_20261208_v1/prepared/public_v1/full_manifest_complete.json)。8来源458记录，45,430个静态采样单位；首次TNBC tar流读取失败的清单原样保留，complete清单是追加恢复版本，未覆盖旧452条记录。

- HCC：11患者、22前后空间记录，B仅10同器官对；C是HCC_source_response，不是pCR。
- GSE246613：33原始身份标签，03T1/T2共同隔离而不宣称独立；C仅26个来源一致的真实pCR标签。5个未知标签冲突和身份有歧义的2个标签不用于C；未连接的参考细胞不混入主训练。
- TNBC473：6患者，含4 TNBC和2 ER，仅A。
- HNSCC：48患者，每人前2个AOI，仅非空间A。
- TONIC：111个有实际细胞记录对应的患者，294单FOV记录，仅A；蛋白不当RNA，坐标尺度未核实则不能解释物理距离。
- GSE249568：单病例15前/79后ROI，B只作病例级训练辅助，无患者泛化测试。
- BRAF与GSE302960：患者身份未确认，整来源锁定；后者仅已有1/15样本小块。

[split_plan_v1.json](/data/yat/BC/output/output_1st_full_1208/joint_dev_20261208_v1/split_plan_v1.json) 固定seed=20261208、large_min=20。

基准开发运行的隔离组数（不是简单按ROI数）：
- TONIC：78 train /17 validation /16 test。
- HNSCC：34/7/7。
- GSE246613：22/5/5隔离组，测试含6条身份标签记录；真正可用pCR端点为18/4/4。
- HCC：8/2/1患者；TNBC473：4/1/1患者。
- 单病例／不足3个未知来源组：train-only exploratory，不制造独立测试。

共生成17个小队列LOO全局运行（HCC11、TNBC6）。每个run只轮换anchor簇，其他簇固定；OOF仅汇总anchor_test，不能把重复出现的非anchor测试记录重复计数。第一轮仅运行base，不计算内部test或完整OOF。

## 首轮真实联合试训

[summary.json](/data/yat/BC/output/output_1st_full_1208/joint_dev_20261208_v1/pilot_01/summary.json)：CPU、1开发轮次、最多32次成功更新、每块64单位×最多64特征、lr=0.001、固定任务权重A/B/C=1、固定预算不选模。

实际：323训练观测、66验证观测、9个训练B分布组、26个训练临床端点；69个预留观测未被训练读取层打开。数据准备是事前固定的静态转换，不能与训练器消费测试载荷混为一谈。

A的8来源各4次成功任务事件；B的HCC/GSE249568各16次；C的GSE246613/HCC各16次。小源重复循环是明确采样策略，不是增加独立患者数。

输出：
- [训练历史](/data/yat/BC/output/output_1st_full_1208/joint_dev_20261208_v1/pilot_01/training/loss_history.json)
- [新联合检查点](/data/yat/BC/output/output_1st_full_1208/joint_dev_20261208_v1/pilot_01/training/checkpoint.pt)
- [载荷访问日志](/data/yat/BC/output/output_1st_full_1208/joint_dev_20261208_v1/pilot_01/data_access_ledger.json)
- [标签访问日志](/data/yat/BC/output/output_1st_full_1208/joint_dev_20261208_v1/pilot_01/label_access_ledger.json)
- [分来源验证报告](/data/yat/BC/output/output_1st_full_1208/joint_dev_20261208_v1/pilot_01/validation_report/README.md)

验证有73条记录、8张图（A5/B1/C2），检查点重载精确复现。pCR验证仅4人、HCC响应仅2人，本轮两者AUROC均为0，不能当作临床有效；这只是短预算、有限特征的初次试训，不是最终性能。A跨来源同名MSE也不意味着相同生物难度，宏汇总只作为声明尺度上的开发摘要，不按它简单排列不同研究的优劣。

## 复现命令

在 `/home/yat/BC_model`，使用 `/data/conda/miniconda3/envs/yat_bc/bin/python`，所有输出路径须新建且父目录存在：

```bash
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python_path=/data/conda/miniconda3/envs/yat_bc/bin/python
"$python_path" -m bc_model.joint_cli plan --manifest <manifest.json> --output <new_plan.json> --seed 20261208 --large-min 20
"$python_path" -m bc_model.joint_cli fit --manifest <manifest.json> --split-plan <plan.json> --run base --output <new_run_dir> --task-mode joint --epochs 1 --max-steps 32 --max-units 64 --max-features 64 --learning-rate 0.001 --seed 20261208 --device cpu
```

尖括号是需替换的路径占位，不是可直接执行的命令。`--run`也可选清单中的某个LOO run_id；仍只训练train/validation，不能自动读取test。

专项整链路测试：[joint_suite_2.log](/data/yat/BC/output/output_1st_full_1208/joint_dev_20261208_v1/checks/joint_suite_2.log)，187 passed，23条旧零维张量初始化警告；首次真实接口暴露的来源metadata投影和二元标签float/int问题已修正并增加端到端覆盖。
