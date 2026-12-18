# TNBC｜从治疗前组织预测微环境重塑

**主问题：已知治疗前浸润水平和治疗计划，空间分布还能否帮助预测未见患者治疗中的微环境？** 先验证可测性和纵向预测，再问能否改善临床响应预测。不把三项结果加成总分。

| 科学任务 | 研究地位 | 需要证明什么 |
|---|---|---|
| 微环境空间生态状态表征 | 辅助 | 在患者留出和空间负对照下，能否识别组成、功能状态与邻域组织？ |
| **治疗条件下的微环境重塑预测** | **核心** | 仅用基线和既定方案，能否预测规定窗口的实测表型，且优于不变、平均变化和静态水平参照？ |
| 重塑辅助的临床响应预测 | 下游验证 | 在相同基线信息下，重塑监督或折外预测的重塑值，能否让患者响应概率更准确？ |

**[统一评测、开发实测与复算入口](docs/BENCHMARK_RESULTS.md)**：已冻结四个公开开发子测，新增 16 行结果，复核 3 行历史参照。原文、作者表、历史汇总和未测项单列。主验证不借用这些分数。

**TONIC 分区密度仍在测量审查阶段。** 控制全组织及核心区基线 CD8 T 细胞密度与已知诱导计划，检验加入边缘区密度后预测治疗中核心区密度的误差是否下降。23 名历史开发候选中，四项分区面积均为正的交集有 17 人，不能当作通过质控人数。未拟合主模型，未读取 TONIC 响应标签。

从[现行科学任务协议](docs/TASK_PROTOCOL.md)和[研究设计草案](configs/task_protocol_draft_v2.json)开始。对照顺序、同输入要求与止步条件见[主实验和各分支基准](docs/TNBC_BENCHMARK.md)，下载状态、原始论文及公开结果复算见[基准证据与源码签收](docs/TNBC_BENCHMARK_EVIDENCE.md)。以下命令只读设计，不训练、不划分患者、不解除封存：

```bash
python -B src/bc_model/task_cli.py list
python -B src/bc_model/task_cli.py describe --task 治疗条件下的微环境重塑预测
python -B src/bc_model/task_cli.py validate --manifest configs/task_protocol_draft_v2.json
```

## 已有工程原型与复现边界

下文介绍可复用的模型组件，不代表已完成以上科学验证。旧清单、目录与冻结检查请走[历史复现入口](docs/TASK_PROTOCOL_V1.md)。

本项目实现两阶段的表达—空间—动态区域层级模型，包含可选 π 类型分支、区域与表型头、治疗后数量/分布/空间头、患者 response 头，以及组成和潜在通讯变化辅助头。区域软归属在每层参与区域图与回传，基线阶段不依赖药物条件。详见 `CONTRACT.md` 和 `docs/FORMULA_AUDIT.md`。

新增的可选虚拟组织研究管线见 [`docs/VIRTUAL_TISSUE.md`](docs/VIRTUAL_TISSUE.md)：包括条件化逐单元表达、可选单细胞几何提案、显式基质、候选通讯、空间分析、患者生存和训练/可视化。该扩展不是经验证的治疗后组织重建或临床模型；未监督的输出头不可视为已训练。旧 `BCModel` 与原有命令仍保留。

单药独立向量、联合及序贯方案的显式输入和检查点限制见 [`docs/DRUG_ENCODING.md`](docs/DRUG_ENCODING.md)。`bc-virtual` 的训练、预测和评价命令默认生成可用的科研风格图片；支持的图种、格式、数据限制和关闭开关见 [`docs/PUBLICATION_FIGURES.md`](docs/PUBLICATION_FIGURES.md)。这些能力不代表药物向量已用真实数据训练，或临床结果已经验证。

基础表达/空间输入与遮蔽重建入口见 [`docs/BASIC_INPUT.md`](docs/BASIC_INPUT.md)：支持 cell、spot、ROI 及可选坐标，不要求临床结局；这是独立预训练原型，不替代虚拟组织/患者预测的监督和门控。GeoMx 示例转换见 [`docs/GEO_BASIC_ADAPTER.md`](docs/GEO_BASIC_ADAPTER.md)。

**重要边界：**这是工程验证原型，不是临床决策工具，也不是已经验证的药效预测模型。`artifacts/` 的合成训练结果和真实数据 smoke 不能当作治疗效果证据。部分模块使用简单首版实现；真正训练前必须完成数据字典、患者/时间点映射、模型选择、终点定义和独立验证。

## 目录与数据边界

- `src/bc_model/`：schema、特征编码、空间图/层级骨干、任务头、损失和指标。
- `tests/`：标准库 unittest；主体为合成数据。若可选 BRAF 或 HCC 文件存在，默认全量测试还会只读取各自的小块数据并执行无临床标签的单步工程 smoke；这不是临床训练或性能验证。
- `docs/`：公式/泄漏审查及已知限制。
- `configs/`：首版样例配置。配置取值是工程默认，不是生物学常数。
- `artifacts/`：本地训练输出和检查点，被 `.gitignore` 排除，不应上传到 Git。
- 原始数据与旧输入包继续保存在 `/data/yat/BC/`。代码不会对其执行写操作，也不操作 STHELAR 下载进程。

## 早期工程原型的环境记录

早期原型使用服务器 Conda `cell2location` 环境：Python 3.10、PyTorch 2.5.1、NumPy、SciPy、h5py 和 AnnData。直接运行上述科学任务命令只需 Python 3.10+ 标准库。真实模型训练所需环境应单独锁定并由用户确认。

运行时不需要登录 GitHub。本项目可使用本地 Git；目前不需要远端仓库或推送。

以下命令假设当前目录为模型项目根目录，且该目录包含 `src/`：

```bash
export PYTHONPATH="$PWD/src"
PY=/data/conda/miniconda3/envs/cell2location/bin/python
$PY model.py --help  # 根目录便捷入口，实际模型实现在 src/bc_model/
$PY -m bc_model.cli --help
$PY -m unittest discover -s tests -v
```

若只希望运行合成数据回归、跳过可选真实 BRAF/HCC 文件及 GPU，用下面的命令；运行前确认两个 `__disabled_...` 路径不存在：

```bash
BC_MODEL_BRAF_H5AD="$PWD/tests/__disabled_real_braf_for_synthetic_regression__.h5ad" \
BC_MODEL_HCC_X_H5AD="$PWD/tests/__disabled_real_hcc_for_synthetic_regression__.h5ad" \
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src" \
$PY -m unittest discover -s tests -v
```

该回归仍会只读药物词表；若本地提供与已知哈希匹配的旧合成 checkpoint，也会运行兼容性测试。跳过不代表相应真实数据或 GPU 已获验证。

## 运行合成数据 smoke

```bash
PYTHONPATH=src /data/conda/miniconda3/envs/cell2location/bin/python \
  -m bc_model.cli smoke --output artifacts/synthetic_seed7 \
  --steps 5 --seed 7 --device cpu

PYTHONPATH=src /data/conda/miniconda3/envs/cell2location/bin/python \
  -m bc_model.cli evaluate --checkpoint artifacts/synthetic_seed7/checkpoint.pt \
  --trust-checkpoint --output artifacts/synthetic_seed7/evaluation.json
```

smoke 用两个独立合成样本：一个输入 π 和人工 LR 兼容度、另一个不输入 π 用于组成辅助头。所有目标均是人工产生，仅检查反向传播与保存/重载。工具会拒绝覆盖已有检查点/结果；更换一个新的 output 目录即可。

**检查点安全：**当前环境 PyTorch 2.5.1 受 [CVE-2025-32434](https://github.com/advisories/GHSA-53q9-r3pm-6pq6) 影响，即使 `weights_only=True` 也不能保证不可信文件安全。`evaluate` 要求 `--trust-checkpoint` 显式声明该文件来自可信来源，且拒绝旧 tar/non-ZIP 容器；这只是防误用措施，不是安全认证。只加载自己生成并保管的 checkpoint，**不要加载网络下载或来源不明的 `.pt` 文件**。smoke 内重载也只针对刚由本程序生成的检查点；后续应在独立环境使用已修复版本 PyTorch 或安全序列化方案。

## 只读 BRAF smoke

```bash
PYTHONPATH=src /data/conda/miniconda3/envs/cell2location/bin/python \
  -m bc_model.cli smoke \
  --input /data/yat/BC/braf_gbm_nuclei_spatial_input/model_input.h5ad \
  --sample primary --max-units 64 --max-genes 128 --use-pi \
  --output artifacts/braf_primary_smoke --steps 3 --seed 7 --device cpu
```

它只抽取一个样本的小块稀疏矩阵，用全原始测量基因的 library size 计算 `log1p(CP10K)`，再保留所选基因；原始输入文件只读。`--use-pi` 读取已有 q05 归一化结果，**它是估计不是细胞组成真值**。BRAF 的真实治疗和 response 未验证，自动关闭条件转移和临床损失；该 smoke 只做空间正则和工程梯度检查。

如果 H5AD 仅有 `X` 而没有 `layers['counts']`（例如经确认的 HCC Visium 副本），需显式添加 `--layer X`；这会保留源 `X` 值，不推断它是 raw counts，也不重新归一化。HCC 的真实 response/治疗列不会被 smoke 自动加载为训练标签。

## 数学与缺失数据

- `feature_mask` 代表是否测量；已测的数值零与未测特征不同。无效的未测占位值不参与归一化。
- 同一空间组单独构图和区域汇聚，不跨切片/FOV 连接；缺空间坐标时不伪造区域输出。
- `pi_prior=None` 时旁路类型分支；保留表达—空间—区域主干。π 不自动推导类型特异表达或配体—受体先验。
- 区域软分配通过 `SᵀAS` 参与可微区域交互并回传；槽位编号本身不是固定生物学语义。
- 未知治疗条件用 `condition_id=-1` 且标注可用性，不等于未治疗对照；患者级应答要求调用 `forward_patient`，并显式标记输入为 baseline。此标记只是调用者声明，真实 provenance、参考特征和标签连接必须上游验证。
- 动态区域 pairwise 监督、MMD 的精确计算在样本量较大时可能有二次复杂度；首版只验证小样本工程功能，未验证大规模训练内存。
- 不同来源的 `π` 或 response 终点不能因为数值形状相同就混用；先进行映射、证据等级和标签定义的审查。

## 尚未完成

1. 本项目 H5AD 读取器默认是单样本、小块 **smoke 适配器**；未提供 registry 时局部 feature IDs 只对该块有意义，不能用于跨数据集联合训练。已有可选 `FeatureRegistry`，但所有输入数据的原始字段到 canonical ID 的来源映射尚未全部实现或验证；不能把未测 panel 当作零值。
2. 外部 cell2location/RCTD 调用、STAIG 冻结模型加载、原始图像切块/encoder、生产级多模态配准和全部原始数据集 reader 未在首版实现。
3. 既往表达统计试验不能验证本轮 TNBC 分区密度预测，也不能替代外部验证或证明临床增益。
4. `List A/B`、BRAF 组名与 cSCC 临床/FOV crosswalk 未解析时不得赋具体药物或结局；不能由统一入口补造监督。
5. 患者级响应训练必须先可靠地把每个 baseline 观测块和终点对应到患者，并保证所有切片/时间点在同一划分；`input_phase` 检查不是临床来源认证。

## 可选：固定跨数据集特征词表

`FeatureRegistry` 只给已经过上游消歧的规范特征分配固定整数，不自行推断基因别名或把蛋白/探针并成 RNA。它只接受 caller 声明的训练集特征集合；这一声明本身不能证明未泄漏测试集。

```python
from bc_model.feature_registry import FeatureRegistry
from bc_model.data.h5ad import load_h5ad_block
from bc_model import ModelConfig, BCModel

# 演示用规范ID，不是整个项目的已验证基因词表。
registry = FeatureRegistry.from_training_keys(
    ["RNA:ENSG00000135218", "RNA:ENSG00000130203"],
    reference_version="example-only",
)
# 输入文件必须事先提供 var['canonical_gene_id']，并经过一对多映射处理。
# block, provenance = load_h5ad_block(path, sample_id="...", registry=registry)
# cfg = ModelConfig(n_features=registry.n_features,
#                   feature_registry_sha256=registry.sha256)
# model = BCModel(cfg, registry=registry)
```

在同一个模型中，各数据集必须加载同一份训练期固定的 registry 和参考版本，设置 `ModelConfig.n_features=registry.n_features`、`feature_registry_sha256=registry.sha256`，并用 `BCModel(cfg, registry=registry)` 绑定实际词表。模型会重算 block 的 keys→ID 并核对 SHA，不能只比较词表长度；恢复真实跨数据集 checkpoint 时也要提供同一份 registry artifact。未登录词表的 key 报错，不偷偷映射成0；未知特征如何处理需要在冻结词表前制定规则。仅对本次选中的特征验证 canonical ID，不能据此宣称整个文件的映射已经正确。当前 H5AD loader 仍是有界子集读取器，不是涵盖12个队列的生产级数据适配流水线。
