# GSE249568 ROI 基础输入适配器

该脚本只支持 GSE249568 的 series matrix，不是四个数据集的通用适配器。它读取本地 gzip，严格解析表格起止标记并将基因/面板行 × GSM 列转置为 ROI × 特征；不训练、不写源文件，不覆盖目标。输出目录须预先存在。运行环境需安装 numpy：

```bash
/data/conda/miniconda3/envs/yat_bc/bin/python tools/prepare_basic_geo.py \
  /data/yat/BC/lung_cancer_GSE249568/GSE249568_series_matrix.txt.gz \
  /path/to/new/roi.npz
```

可重复指定 `--gsm GSM...` 选择 ROI 子集（按原矩阵列顺序输出，未知或重复 GSM 报错）；元数据明确记录是否选择了子集及来源总数。默认保留全部 ROI。只保留原始值解析为 float64，不归一化；数值尺度未知，**不是原始 counts 输入**。NA、非有限或 float32 无法承载的数值明确失败；不把缺失填成实测零。输出只在完整校验之后以排他创建方式写入。限制压缩文件 64 MiB、解压文本 128 MiB、单行 2 MiB、矩阵 400 万元素。

`x`、`feature_mask`、`feature_keys`、`metadata` 满足基础输入契约，mask 是该原始面板所有非控制特征的实测掩码。原表的 `Custom Negative Probe`、`Negative Probe` 两行不当作 RNA 特征，而分别保存在 `control_original_ids` 和 `control_x`；`feature_source_indices`、`control_source_indices` 可恢复全部源特征行的顺序及数值。基础加载器不读取这些额外 control 数组，因此它们不参与模型。`sample_ids`、`sample_titles`、`sample_labels` 原样保留 GSM、标题和原始样本标签，处理前后阶段仅来自标题，不据此推断其他身份。`feature_original_ids` 保留对应源 ID_REF。按该数据集命名的 `RNA:GSE249568_PANEL:<百分号编码ID>` 是隔离的面板内标识，仅供基础 RNA 模态输入；表内包含合并基因及家族标签，未验证为规范基因映射，不能直接与其他数据集同名特征等同。百分号编码是 UTF-8 可逆表示，不做别名或生物学映射。

metadata 标明 `unit=roi`、source、`scale=unknown`。没有坐标，故省略 `pos`；也不提供 patient 级标签和 `group_ids`，不创造邻接关系，不能做细胞级空间指标或据此声明患者级隔离。实验为探索性数据适配，不能据此声明临床预测能力。

测试：

```bash
/data/conda/miniconda3/envs/yat_bc/bin/python -m unittest discover -s tests -p test_prepare_basic_geo.py -v
```
