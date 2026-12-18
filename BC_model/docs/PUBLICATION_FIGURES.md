# 可追溯的研究绘图模块

本模块仅供研究和工程检查，**不代表符合任何期刊规范，也不是临床工具或疗效证据**。普通绘图只读取已有预测和可选的评价汇总；启用完整曲线上下文时，校验器还会对选定的原始载荷做字节摘要核对，须有对应读取权限。两种模式都不加载检查点，不从患者标签重算曲线或挑选阈值。全部来源、单位、限制和可用性依赖上游声明，不能由图像证明真实性或独立验证状态。

## 模型命令运行后自动生成

`bc-virtual demo`、`fit`、`predict` 和 `evaluate` 命令成功结束后默认自动生成科研图，写入各自新输出目录下的 `publication_figures/`；预测生成空间、功能和可用的重塑图，训练生成实际训练历史图，评价生成实际可用的评价汇总图。命令输出 JSON 的 `publication_figures` 字段给出图数、跳过数和 `manifest.json` 路径；没有足够数据时可为零，原因见清单。数值报告不会因为画图而改变。

所有四个命令均支持 `--no-publication-figures`（不生成新增论文风格图）、`--figure-formats png,pdf,svg`、`--figure-dpi 300`、`--figure-style clean|compact|presentation` 和 `--figure-synthetic`；预测命令另有 `--figure-max-features 3` 与 `--figure-max-gene-sets 6`。选项在主任务前校验。`--no-publication-figures` 不关闭模型原有的 `spatial_plots`/样本图。默认运行后图目录不可覆盖；如数值结果已保存但出图报错，请使用下方独立命令指定另一个新的图目录，不要重复训练或覆盖结果。

上述自动衔接适用于命令行；直接从 Python 调用原有 `run_fit`、`run_predict` 或 `run_evaluate` 时，需显式调用下方绘图接口。真实治疗方案和标签仍需独立审计；示例图不能证明模型性能。

## 独立命令

```bash
cd /home/yat/BC_model
export PYTHONPATH=/home/yat/BC_model/src
PY=/data/conda/miniconda3/envs/graphst_env/bin/python

# 默认目录为预测目录下 publication_figures；该目录必须不存在。
$PY -m bc_model.publication_plots /path/to/prediction_dir \
  --evaluation-report /path/to/evaluation_dir/evaluation.json \
  --style clean --formats png,pdf,svg --dpi 300

# 不需要评价时省略 --evaluation-report；可指定新的输出目录。
$PY -m bc_model.publication_plots /path/to/prediction_dir \
  --output-dir /path/to/new_figure_directory --style compact \
  --max-features 3 --max-gene-sets 6
```

样式是 `clean`（默认）、`compact` 或 `presentation`。默认 300 dpi PNG，以及矢量 PDF 和 SVG；可用 `--formats png` 等调整。PDF 字体请求 TrueType 嵌入，SVG 优先保留文字，但最终可编辑性取决于本地字体与查看器。默认英文图示文本；用户提供的非英文名称原样保留，如本机无对应字体可能缺字，需自行安装/配置可信字体并检查成图；不会下载字体。`--synthetic` 强制所有图显示 **SYNTHETIC / NOT CLINICAL**，如果来源已标记 SYNTHETIC，即使不传该选项也不会移除标记。人工合成数据来源不总能自动从通用预测 notice 推断，演示必须显式传参。

输出最终目录必须不存在且其父目录必须存在，文件均使用独占创建，不覆盖任何原有文件。中途出错可能保留部分已新建目录；检查后请使用另一个新路径，不自动清理。输出 `manifest.json` 记录图像文件、输入文件绝对路径与 SHA-256、数据类型、患者/样本、FOV 或不适用、单位、有效数量、坐标依据、可用性与跳过原因。散点图轴标签、标题与说明也提供单位与局限；如文件名或患者/样本 ID 敏感，请在安全环境保存和分享整套图与 manifest。

## 可调用接口

```python
from bc_model.publication_plots import (
    generate_publication_figures,
    generate_evaluation_figures,
    generate_training_figures,
)

prediction_manifest = generate_publication_figures(
    prediction_dir, output_dir=None, evaluation_report=None,
    formats=("png", "pdf", "svg"), dpi=300, style="clean",
    max_features=3, max_gene_sets=6, synthetic=False,
)
# 只画已有评价汇总，不重复生成预测图；默认目录在评价目录下。
evaluation_manifest = generate_evaluation_figures(
    prediction_dir, evaluation_report, output_dir=None,
    formats=("png", "pdf", "svg"), dpi=300, style="clean", synthetic=False,
)
# 只画已记录训练历史；默认目录在训练目录下。
training_manifest = generate_training_figures(
    training_dir, output_dir=None,
    formats=("png", "pdf", "svg"), dpi=300, style="clean", synthetic=False,
)
```

各函数返回 manifest 字典，主要字段为 `output_directory`、`sources`、`figures`、`skipped`。`evaluation_report` 接受 `evaluation.json` 文件或其目录。未提供曲线上下文时，普通评价图使用顶部按终点合并的汇总，并标注 pooled；不解码含患者明细的 `by_dataset`。仅绘已有、有限、可用的 AUROC、AP、Brier、预设阈值指标和生存指标，缺失不记 0。报告应与预测及其引用文件、检查点摘要和划分一致，否则跳过评价图。

使用 `--curve-config` 或在评价图 API 提供完整 `manifest_path, registry_path, curve_config_path, expected_split, expected_report_sha256` 时，另走[严格绑定的分来源曲线](EXPERIMENT_METRICS.md)。任何绑定不符即拒绝，不能静默回退。只把验证通过的汇总传给绘图器。表达均值和方差按患者等权分别对照原值不变；仅监督表达矩时，不生成完整分布对照，也不解释为空间密度重塑。摘要检查不证明独立性或前瞻冻结；训练集不属于独立验证。

训练图从 `history.json` 的实际 `rounds[].mean_patient_loss`、`rounds[].max_gradient_norm`、`rounds[].validation.score` 分别绘制，不连接缺失轮次，也不把验证选择分数称作训练损失或测试指标。没有记录值就跳过。

## 空间和重塑图的解释

- 每张空间图只显示一个导出的 group（FOV）与一个基因或程序。样本报告中 `selected_features` 非空时，优先按用户在分析配置中指定的顺序绘制；缺失、未测或超上限的项记录到清单。未指定时才按 NPZ 列顺序回退；默认最多三个有实测值的特征和按名称排序的六个报告支持程序，上限可设为 0。默认选择不是生物标志物筛选。单个特征的掩码和程序的逐单位基因覆盖掩码均被遵守；缺测点以 `x` 表示，而非 0。
- 程序从 `analysis.remodeling.functional` 的 `gene_set_feature_ids`、`gene_set_size` 和 `min_gene_coverage` 重算逐单位均值，保留未匹配基因在覆盖率分母中；阈值缺失、状态不可用、无有效单位时不着色。缺少重塑报告时不会信任旧版绘图的较宽松 gene_sets 着色。表达预测还须同时具备患者报告的条件特异 `block:expression_mean` 或 `block:paired_expression_nll`、可用声明和 NPZ 逐特征掩码，仅方差监督不足以着色。共享模型的这些监督和覆盖声明不证明当前患者、单元或某一特征的预测准确。
- 基线及模型条件表达不是实测前后配对；每个 FOV 的同一基因或程序在两阶段均有值时使用共享色标，否则明确标注仅该图尺度。各阶段/单位可用基因或单位可能不同，即便共享色标也**不能直接解释为可比变化或治疗效果**；不同 FOV 的色标单独确定，不跨图比较。坐标单位仅当有效重塑报告明确声明微米时标为 µm，否则为未指定；导出组 ID 在上游可能默认全为 0，不能自动证明真实 FOV。
- `predicted_geometry` 存在也不足以使用坐标：只有条件可用任务明确包含 `block:geometry_mean` 且坐标有效才采用模型位置提案；否则用标注为固定基线的坐标，缺少坐标依据则跳过。位置提案不是实测、追踪、迁移或细胞谱系。spot 使用方形点并标为 spot，绝不称单细胞。
- 重塑图只画报告中状态 `available` 且数值有限的**基线**各 FOV 点汇总：肿瘤邻域 CD8 富集、效应细胞到肿瘤巢和 CD8 到肿瘤边界的中位距离、核心/间质免疫密度比、状态加权富集和有效邻近频率。只要缺失就记录原因；有效邻近的已决/未决中心数、权重排除数等在报告存在时展示。图中的每个点是一个报告汇总，不是细胞分布，不构造箱线、小提琴、误差条、p 值或统计组间比较。视野和程序汇总每页最多 10 行，每类最多 100 页，超出部分的数量与页码范围在清单中明确记为 skipped，不改变原报告。未提供已验证公式和 ECM/CAF 证据的 SIBI 明确记为 unavailable，不绘数值。
- 功能均值来自报告、针对**样本全体可用单位**，不自动限 CD8；RNA 均值不是蛋白或实测细胞活性。基线注释、多边形、面积和来源均是调用方声明；不自动用于疗后，因而不画虚假的重塑前后变化。视野边缘、组织空洞与有效面积可能造成偏差，当前没有自动边缘校正；半径邻近仅是代理，不等于膜接触。

## 纯合成示例（只在新建临时目录写入）

下面调用测试夹具创建人工数值，**不读取任何患者或真实数据**。`mktemp` 创建唯一目录；命令打印实际输出路径。图内标为 SYNTHETIC / NOT CLINICAL，不能用于科学或临床结论。

```bash
cd /home/yat/BC_model
export PYTHONPATH=/home/yat/BC_model/src:/home/yat/BC_model/tests
PY=/data/conda/miniconda3/envs/graphst_env/bin/python
DEMO=$(mktemp -d /tmp/bc_publication_demo.XXXXXXXX)
$PY -c 'from test_publication_plots import make_synthetic_fixture; import sys; make_synthetic_fixture(sys.argv[1])' "$DEMO/prediction"
$PY -m bc_model.publication_plots "$DEMO/prediction" --synthetic
printf 'Synthetic figures: %s\n' "$DEMO/prediction/publication_figures"
```

## 测试

```bash
cd /home/yat/BC_model
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/home/yat/BC_model/src \
  /data/conda/miniconda3/envs/graphst_env/bin/python \
  -m unittest discover -s tests -p test_publication_plots.py -v
```

测试仅使用临时目录中构造的合成或缺失数据，不证明任何模型在真实患者上的科学有效性。
