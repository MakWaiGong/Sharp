# 基准证据与源码签收｜TNBC

2026-12-18 · [返回主实验和分支设置](TNBC_BENCHMARK.md) · [版本和文件摘要](../configs/benchmark_assets_v1.json)

**证据分三层**：论文或仓库报告的数值；从作者公开结果表重算的均值；同一患者外折上重新训练或推理的结果。前两层不能填进第三层。本页记录最初物料签收时的状态，不包含[后续开发集补测和更新的论文核查](BENCHMARK_RESULTS.md)。

## 现成数字能说明什么

| 数据和设置 | 方法与数值 | 本轮证据 |
|---|---|---|
| spora，Danenberg 乳腺队列，细胞表型线性探针宏 F1 | VirTues 0.611，KRONOS 0.355 | [原文表 1 和附录表 A3](https://arxiv.org/html/2610.24002)：sp32 预训练含该队列，KRONOS 在该表标为未含。仅作原协议参照 |
| CentiGraph 附加线性探针，Danenberg 子集，45,725 细胞、142 个患者标识、5 折 | 测量标记 0.379582，KRONOS 修正版接口 0.403653，CentiGraph 0.415679 | [作者结果包](https://zenodo.org/records/25217313)的 `linear_probe_per_cohort.csv`，按相同子集核对。这里的 142 不是 Stanford 队列。和上一行不同划分及接口，不横排名次 |
| CentiGraph，同一批 9 个队列各等权，宏 F1 的平均值 | 测量标记 0.576368，KRONOS 修正版接口 0.575953，CentiGraph 0.600618 | 27 行公开分数复算，不是逐细胞重新打分。差距提示必须保留简单标记探针；不证明治疗中表型预测能力 |
| NicheFlow，原版小鼠胚胎发育数据，固定 GLVFM，5 个不同 run 等权 | `test/x/mae`：NicheFlow 0.892534、RPCFlow 1.045192、SPFlow 1.015576；对应 `test/nn_class/f1`：0.663792、0.586428、0.251151 | [官方包](https://figshare.com/articles/software/NicheFlow_-_Data_Checkpoints_and_Results/30426610) `main_results.zip` 中三份原表复算。不是肿瘤或临床患者，不可作密度 MAE 阈值 |

两个重要反例：原生时空轨迹模型可能见过同一组织区域，不能据此推断跨患者泛化；临床模型若看过早期治疗中组织，不能拿其结果要求只看基线的模型达到。近期 PerturbRx 已研究通过干预表征改善药物响应，因而“先预测变化再预测响应”本身不足以支持首创。更具体的贡献应定位在**可实测的纵向空间中间表型、同预算患者留出预测及其独立增量检验**。

## 已落盘材料

lqh 数据盘隔离目录：`/data/yat/BC/benchmarks/tnbc_spatial_20261218/`。11 个 GitHub 代码来源，629 个文件，另有 2 个 PyPI 源码发行包。不是 13 个已训练模型。每个 Git 源单独存放，上游分支 HEAD 固定到完整提交；逐文件与上游 Git blob 核对，下载侧和服务器侧复核 SHA-256。完整表示该提交下全部普通文件内容，不含 Git 历史和子项目依赖，不保证可执行位或安装完成。子集指保留实现、声明和许可，排除数据、权重、重型示例等，具体排除项见同名 `.manifest.json`。只读登记，不能把不同许可的代码混入模型分发。

| 来源与固定版本 | 许可 / 文件 | 决策与主要依赖 |
|---|---|---|
| [SpaceCat](https://github.com/angelolab/SpaceCat/tree/38ba70ecde65b524238cdb37d8103b4f2cfcc99e) | MIT · 7/69 | 首选特征参照。Python 3.10–3.11；不取其附带 TONIC 示例，避免混入保护名单。按医院/平台分开检查细胞类型、有效面积及掩膜 |
| [CellCharter](https://github.com/CSOgroup/cellcharter/tree/be3e7e87de26220491abfa4c374156e95a544ea4) | BSD-3 · 42/176 | 首选生态位对照。此快照要求 Python ≥3.12；不取测试权重，用训练侧冻结的词典和读出 |
| [QUICHE](https://github.com/jranek/quiche/tree/a9077f242ead80577c2aa4aedd46e25798e4475b) | MIT · 21/24 | Python ≥3.9、<3.11，完整富集需 R 依赖。作者说明独立仓仍在从论文代码搬迁；统计差异分析本身不预测未来 |
| [SpaCEy](https://github.com/saezlab/SpaCEy/tree/2811c531b6b2dd2b3883b3029a0a74b4d51e1072) | GPL-3.0 · 58/58 | 重点患者图模型适配。原仓重点是生存/进展，Python 3.11、PyG、GPU。其折表是图像 ID，不移植到 TONIC；按患者重建，再换监督头。依赖与实现独立隔离 |
| [CellOT](https://github.com/bunnech/cellot/tree/522d2b953da8ad244fcf36f64521487fdf763788) | BSD-3 · 57/57 | 非空间分布对照；仓库推荐 Python 3.9.5。无区域面积分母，不直接比核心区密度 |
| [NicheFlow](https://github.com/kristiyansakalyan/nicheflow/tree/61c79f445c7d282a49fe69b55ddf7ea9e03aad17) | MIT · 124/124 | 含 RPCFlow、SPFlow 对照配置。Python 3.11–3.13、Torch 2.5.1；原协议另需分类器检查点。不能借用留出患者未来空间网格 |
| [VirTues](https://github.com/bunnelab/virtues/tree/d2c25e1c1ea7184f98802c5cfe19f0afe53a2c7e) | MIT · 33/94 | 图像组优先。代码许可不覆盖所有权重；[模型说明](https://github.com/bunnelab/virtues/blob/d2c25e1c1ea7184f98802c5cfe19f0afe53a2c7e/README.md#L109-L121)注明 sp32/imc14 为 CC BY-NC，sp31 为 MIT。NeoTRIP/Wang 的预训练暴露须按具体权重复核，未排除时只报暴露组 |
| [KRONOS](https://github.com/mahmoodlab/KRONOS/tree/26f1bc02f9ee3a7da3d37ebc63179b2f73e5bc0b) | CC BY-NC-ND 4.0 · 40/40 | 原样隔离，非商业、禁止分发改编版。[权重](https://huggingface.co/MahmoodLab/kronos)须授权，未代为接受；不混用后续模型版本 |
| [CentiGraph](https://github.com/s4n9hyun/CentiGraph/tree/9c97629e0c20f8a65761fb95cf804a6f0dcf058a) | Apache-2.0 · 66/66 | 新预印本候选，须标记、分割、双尺度图像和邻域。Torch/Triton、图像编码器和图模型权重另核。不是纯坐标表基线 |
| [spora-bench](https://github.com/bunnelab/spora-bench/tree/4aa9e05098ee602a0b2b5986fd25c790b18999e2) / [spora-io](https://github.com/bunnelab/spora-io/tree/ef15868cb8eae512c79eadf6014732165ec6996a) | 分别 CC BY-NC-ND 4.0 · 145/145；MIT · 36/54 | 原生评测工具和数据接口，不是两个模型。基准原样隔离，不改写分发。未下载全量影像；参考论文患者 80/20 划分，验证从训练中取，公开预训练暴露单列 |
| [CatBoost 1.2.10](https://pypi.org/project/catboost/1.2.10/) / [TabPFN 10.5.0](https://pypi.org/project/tabpfn/10.5.0/) | 各 1 个 sdist，代码 Apache-2.0，第三方项另计 | 已核 PyPI SHA-256、包目录和实现入口，不构建。前者优先；后者待指定本地回归权重和许可，关闭可能的在线访问与遥测，不上传病例 |

**暂不获取**：[HEIST](https://github.com/Graph-and-Geometric-Learning/HEIST/tree/3679a981d8edebc3d0cc25f20ea929e8a1d5b933)非常适合细胞表，但本次仓库树未见明确 LICENSE，仅查树元数据；其论文报告的是多类跨组织下游任务。SPACE-GM 可作第二套图模型，先确认可复现实现与输入。PerturbRx 当前所读预印本的复现声明为待发表公开。TONIC 原研究仓未核定整仓许可，仅查阅[分析说明](https://github.com/angelolab/publications/blob/6f733fb9821af1df48fd1ea619604acfe2f03e10/2024-Greenwald_Nederlof_etal_TONIC/README.md)与方法脚本；其分时点 Lasso 分类不是患者级区域回归。原有 13 套方法目录及独立 STAIG 目录不重复下载，目录存在不代表运行通过。

## 数据签收与阻断

| 材料 | 实际状态 | 不可误用 |
|---|---|---|
| [TONIC](https://zenodo.org/records/17065908) | 原存档 5,834,886,250 字节和说明 PDF 均与 Zenodo MD5 一致。只查目录和必要表头，未查患者行。作者说明见[主方案](TNBC_BENCHMARK.md) | 历史 38 通道试验不是此区域目标，未取得新训练授权 |
| [Stanford TNBC MIBI](https://zenodo.org/records/14290163) | 新取 `stanford_preprocessed.h5ad`，791,282,152 字节，CC BY 4.0。按 HDF5 元数据、分组键、类别和坐标检查；无终点值读取 | 不自动视为基线活检。142 名标识、277 个视野、单一原发时相；不能补纵向配对 |
| [SCOPE](https://zenodo.org/records/23672783) | 只取说明、生态位词典和示例查询结果，不是全量 Zarr。作者说明中 Stanford 为 271 个 ROI、1,071,153 个输入细胞 | 与上述 H5AD 的 277 个视野、1,073,456 行不同。需在同源图像和细胞键上做交集，不能按行拼接；同源不独立 |
| [CentiGraph 结果](https://zenodo.org/records/25217313) | 取公开结果、超参汇总和语料清单包，CC BY 4.0 | 不是原图、逐患者预测或模型复现 |
| [NicheFlow 数据与结果](https://figshare.com/articles/software/NicheFlow_-_Data_Checkpoints_and_Results/30426610) | 取 154,399,912 字节数据包和 22,133 字节主结果包，均与发布方 MD5 一致；数据包有三份 pickle，只核 ZIP 和 CRC，不反序列化。[DataCite 版本记录](https://api.datacite.org/dois/10.6084/m9.figshare.30426610.v1)为 CC BY 4.0，Figshare API 许可字段为空 | 保持隔离，使用前复核各上游条款与安全转换，不运行不受信任的 pickle；未取检查点 |
| [NeoTRIP](https://zenodo.org/records/7990870) | 原记录受限，只取公开登记。未取 119 份基线衍生样本 | 不绕过受控访问，不代签，不当作 119 对 |
| [SpaCEy 预处理数据](https://zenodo.org/records/17710588)、[cSCC 两期数据](https://zenodo.org/records/19665739) | 仅查公开登记，分别可用于原生图模型检查和跨癌种测量方法验证 | 不重复采购大包，不当 TNBC 验证；后者术后标本不等于治疗中活检 |

## 只读复核

```bash
# 在 BC_model 目录；校验文件字节与锁定签收单，仅读取两份已知结果包中的汇总表
python -I -B tools/audit_benchmark_assets.py --root /data/yat/BC/benchmarks/tnbc_spatial_20261218
# 合成患者的评分器及相关回归；不调用第三方基线
PYTHONPATH=src CUDA_VISIBLE_DEVICES='' python -B -m pytest -q -p no:cacheprovider tests/test_paired_benchmark.py tests/test_metrics.py tests/test_research_tasks.py
```

## 核验文献

按 2026-12-18 可检索记录整理的定向调研，不是系统综述。使用 PubMed、Crossref、arXiv 和可用的 OpenAlex 记录，部分索引受限。18 条题名、第一作者、年份均经注册记录核对，不等同全文均已取得。NicheFlow、PerturbRx、spora、HEIST、KRONOS 用了可读全文片段；TONIC、QUICHE、SpaCEy、VirTues 等本次未能由全文端点完整读取，按可用摘要、官方代码、数据说明限定判断。以下 arXiv 项引用所读版本，不能据预印本日期推断后续发表状态。

1. Greenwald, N. F. et al. [Temporal and spatial composition of the tumor microenvironment predicts response to immune checkpoint inhibition in metastatic TNBC](https://doi.org/10.1038/s43018-026-01114-5). Nature Cancer 7, 435–450 (2026).
2. Wang, X. Q. et al. [Spatial predictors of immunotherapy response in triple-negative breast cancer](https://doi.org/10.1038/s41586-023-06498-3). Nature 621, 868–876 (2023).
3. Ranek, J. S. et al. [The automated computational workflow QUICHE reveals structural definitions of antitumor responses in triple-negative breast cancer](https://doi.org/10.1038/s43018-026-01122-5). Nature Cancer 7, 451–468 (2026).
4. Varrone, M., Tavernari, D., Santamaria-Martínez, A., Walsh, L. A. & Ciriello, G. [CellCharter reveals spatial cell niches associated with tissue remodeling and cell plasticity](https://doi.org/10.1038/s41588-023-01588-4). Nature Genetics 56, 74–84 (2023).
5. Rifaioglu, A. S. et al. [SpaCEy links spatial tissue patterns to clinical outcomes using explainable graph neural networks](https://doi.org/10.1038/s41467-026-77924-z). Nature Communications 17 (2026).
6. Wenckstern, J. et al. [The Virtual Tissues foundation model resolves spatial proteomics across scales](https://doi.org/10.1038/s41586-026-10884-y). Nature 657, 744–754 (2026).
7. Bunne, C. et al. [Learning single-cell perturbation responses using neural optimal transport](https://doi.org/10.1038/s41592-023-01969-x). Nature Methods 20, 1759–1768 (2023).
8. Hollmann, N. et al. [Accurate predictions on small data with a tabular foundation model](https://doi.org/10.1038/s41586-024-08328-6). Nature 637, 319–326 (2025).
9. Ahlmann-Eltze, C., Huber, W. & Anders, S. [Deep-learning-based gene perturbation effect prediction does not yet outperform simple linear baselines](https://doi.org/10.1038/s41592-025-02772-6). Nature Methods 22, 1657–1661 (2025).
10. Sakalyan, K., Palma, A., Guerranti, F., Theis, F. J. & Günnemann, S. [Modeling Microenvironment Trajectories on Spatial Transcriptomics with NicheFlow](https://arxiv.org/abs/2511.00977) (2025).
11. Inoue, Y., Jeong, M., Hero, A., Kuang, R. & Luna, A. [PerturbRx: Learning Treatment-Conditioned Latent Transitions for Patient Drug Response Prediction](https://arxiv.org/abs/2608.21349) (2026).
12. von Querfurth, B. et al. [spora: A Unified Multimodal Dataset and Platform for Spatial Proteomics](https://arxiv.org/abs/2610.24002) (2026).
13. Madhu, H. et al. [HEIST: A Graph Foundation Model for Spatial Transcriptomics and Proteomics Data](https://arxiv.org/abs/2506.11152) (2025).
14. Shaban, M. et al. [A Foundation Model for Spatial Proteomics](https://arxiv.org/abs/2506.03373) (2025).
15. Lee, S., Han, S. & Kim, K. [CentiGraph: a cell-centric graph Transformer for self-supervised single-cell representation learning in spatial proteomics](https://doi.org/10.64898/2026.12.10.773108) (2026).
16. Wu, Z. et al. [Graph deep learning for the characterization of tumour microenvironments from spatial protein profiles in tissue specimens](https://doi.org/10.1038/s41551-022-00951-w). Nature Biomedical Engineering 6, 1435–1448 (2022).
17. Lin, X. et al. [Generative modeling of spatially resolved perturbation responses with CONCERT](https://doi.org/10.1101/2025.11.08.686890) (2025).
18. Sun, E. D., Buendia, A., Brunet, A. & Zou, J. [SpatialProp: tissue perturbation modeling with spatially resolved single-cell transcriptomics](https://doi.org/10.64898/2025.11.30.691355) (2025).
