# TME-JEPA｜三阶段训练入口

从完整仓库根目录运行[方法入口](scripts/train.py)。它使用 PyTorch 在 CPU 做真正的反向传播和 AdamW 更新，**命令行只接收内置合成样例**。不读取平台配置、患者资料或私测答案，不下载权重，不提交、不自评。方法登记仍为 `planned`；入口可执行不代表真实训练已获批准。轻量 SDK 不需要安装 PyTorch。

## 快速开始

在已有的[方法环境](environment.yaml)中运行。该文件记录实测直接依赖，不是完整系统锁；`+cu124` 是安装包构建标识，不表示本轮使用过 GPU。另跑 rna_to_adt_citeseq 集成测试需要平台科学依赖（SciPy、h5py 等）。

```bash
# Linux：创建独立父目录，训练命令独占其下的新目录，重跑不得复用。
work=$(mktemp -d)
python -B -m methods.tme_jepa.scripts.train --synthetic --stage all \
  --steps 8 --seed 17 --checkpoint-at 4 --output "$work/demo"
```

只改静态编码器时把 `--stage all` 改为 `--stage 1`，并指定新的 `--output`。`all` 顺序运行 I → II → III，每阶段写在 `stage1/`、`stage2/`、`stage3/` 子目录；单阶段直接写在指定目录。默认参数见[训练配置](configs/train.yaml)，命令行可覆盖 `--steps`、`--seed`、`--width`、`--batch-size`、`--learning-rate`。`steps` 表示每次拟合的总更新步数，不是 epoch；每步在训练成员中无放回抽取至多 `batch_size` 个，跨步可重复。阶段 I 按视野，II 和 III 按患者。选择固定末步，不按留出结果选择权重。

**预算**：默认串行运行含 3 次主拟合和 2 次从零开始的内折预测器拟合，共 `5 × 8 = 40` 步。单独运行或恢复 III 会按其依赖的 II 配方重新生成两折特征；实际总开销包括内折重训，回执的 `updates` 只记当前主拟合，`inner_fits` 单列。单批演练不报告临床效果。

### 分阶段、续训与回读

```bash
# PIN1、PIN2 取自各自上一阶段成功时单独留存的 checkpoint_sha256，不从待验权重重算。
python -B -m methods.tme_jepa.scripts.train --synthetic --stage 2 \
  --parent "$work/demo/stage1/checkpoint.npz" --expected-sha256 "$PIN1" --output "$work/second"
python -B -m methods.tme_jepa.scripts.train --synthetic --stage 3 \
  --parent "$work/demo/stage2/checkpoint.npz" --expected-sha256 "$PIN2" --output "$work/third"
# 把首阶段总预算从 8 增至 12，另存新运行；自定义非默认参数须保持一致。
python -B -m methods.tme_jepa.scripts.train --synthetic --stage 1 --steps 12 \
  --resume "$work/demo/stage1/checkpoint.npz" --expected-sha256 "$PIN1" --output "$work/extended"
```

每阶段保留 `plan.json`（来源、配置、特征/划分摘要和依赖）、`loss.jsonl`（每步分量与梯度范数）、`checkpoint.npz`（当前及冻结上游模型、当前优化器）和 `receipt.json`（完成步数、参数变化、摘要与回读状态）。独立保留回执；如指定 `--checkpoint-at 4`，另有 `step-4.npz` 和 `step-4.json`。中途断开先核对留存摘要，用 `--resume` 加中途文件和原总预算恢复，不能拿半成品作 `--parent`。正常捕获的错误在已预留目录记录 `failure.json`，强制终止可能来不及写；没有成功回执不算完成。修正后用新目录，不覆盖、不自动清理。检查点仅限本版本可信合成运行，不登记为公共权重。

```python
from methods.tme_jepa.src.training import load_for_inference
models = load_for_inference(absolute_checkpoint_path, retained_sha256)
encoder = models[1].online  # eval、冻结；仅适用于本次特征字典
```

## 模型和输入契约

```text
各平台 → 数据适配 → 五个模态编码器（同模态跨平台共享）
                         │
                    共享组织编码器
                         │
                  当前组织隐状态 Z₀
                    ┌────┴──────────────────────┐
                    ▼                           ▼
          I · 掩码预测与当前重建         II · Z₀ + 已知治疗计划
                                                │
                                          预测未来隐状态
                                           │          │
                                           │      联合生成局部组织
                                           │          │
                                           │      提取预测表型
                                           └────┬─────┘
                                                ▼
                                        III · 临床双路读出
```

**阶段 I**：scRNA、空间 RNA、空间蛋白、Bulk RNA、H&E 各有编码器。缺失模态可跳过，不能把未测值补成实际阴性。预测人工遮挡的隐状态与解码观测是两个目标。只在真实可匹配的层级监督跨模态关系。见[设计配置](configs/stage1.yaml)。

**阶段 II**：预测给定取材条件下的局部组织分布，不恢复唯一切片，不追踪细胞。生成时联合表示细胞数量、位置、类型及标记；不能读取实际随访面积、细胞数、坐标或残余癌状态。静态补全并非该阶段的输入前提。见[预测边界](configs/stage2.yaml)。

**阶段 III**：分别比较静态基线、预测隐状态、生成组织表型及双路融合。训练患者的临床特征由折外预测生成；真实治疗中测量作为额外信息对照，不计入治疗前模型成绩。见[临床读出边界](configs/stage3.yaml)。

| 修改点 | 当前实现与限制 |
|---|---|
| [投影张量](src/inputs.py) | 一个 `Field` 对应一个视野、一次测量和一种粒度。同位置多模态须显式确认对应关系、组织身份、行 ID 和顺序；特征顺序按每模态的字典检查。图像用已提取的小块特征，不含 WSI 原图处理。未测掩码与人为遮挡分离。 |
| [静态训练](src/encoders.py) | 按模态共享的面板 MLP，先遮挡再融合。固定微米尺度指数距离衰减，拒收像素坐标。预测可见上下文对应的 EMA 教师隐状态，另在被遮挡且实测的元素上重建。仅适于小视野，距离计算仍是二次复杂度。 |
| [未来组织](src/forecasting.py) | 冻结第一阶段；同患者、同病灶、不同标本、预定时点严格匹配。一个预定矩形内，数量分布支持 `1…max_cells`，位置、类型和连续标记共享混合分量；输入不含实际随访几何。训练损失含状态、数量、逐细胞联合分布。未覆盖空视野、复杂边界或多切片配准。 |
| [四路对照](src/readouts.py) | 静态预训练与临床训练成员完全分开；按给定内折重新拟合 II，在各自未见患者上生成特征。先逐次抽样计算数量、类型比例、标记均值、坐标离散度，再按患者平均。四个二元头同批更新。合成终点不是 pCR，这些摘要也不是已批准的 J、D、F、Q。 |
| [训练编排](src/training.py) | 内置合成成员及划分仅供单机诊断。方法实现分别提供 `fit_static`、`fit_forecast`、`cross_fit`、`fit_readouts`，只接受张量和已给定的成员关系。后续真实部署仍需由上游独立核实授权、匹配证据、划分与预算。 |

## 对接平台时的最小分工

[rna_to_adt_citeseq 适配器](src/adt.py)是第一阶段的单细胞任务分支，不会把 ADT 冒充空间蛋白或把来源批次当患者。只在同一授权视图、同一明确折、已对齐的 RNA / ADT 轴上运行。操作端先取 `train`，方法拟合结束后才给 `test`；训练侧用掩码预测、重建和配对 ADT 损失，测试侧仅接收 RNA，按块返回 `units`。下面是接口示意，当前仅在[平台合成夹具](tests/test_rna_to_adt.py)上演练：

```python
from methods.tme_jepa.src.adt import fit_rna_to_adt, predict_rna_to_adt
from methods.tme_jepa.src.config import recipe
net, trace = fit_rna_to_adt(projected_train_view, recipe())
units = predict_rna_to_adt(net, projected_test_view)
```

由受信宿主按[原生任务契约](../../docs/native_benchmarks.md)附加摘要并封存，方法不持有配置或评价对象。rna_to_adt_citeseq 以来源批次留出，无固定验证集，不证明供体独立。这里没有接通其他 20 个候选范围；也不从无微米标定的 spatial_domain_dlpfc 直接推断物理距离。

用[两折合成对照](tests/README.md#两折合成对照另行执行)可比较第一阶段单细胞分支与岭回归，核对提交、独立计分和逐项复算。旧版[编码器](../../history/BC_model/src/bc_model/tme_jepa.py)、[组织层级](../../history/BC_model/src/bc_model/tme_hierarchy.py)和[预测头](../../history/BC_model/src/bc_model/tme_future.py)仅作历史参考。新实现不加载历史包，不声称复现旧版或完成临床验证。
