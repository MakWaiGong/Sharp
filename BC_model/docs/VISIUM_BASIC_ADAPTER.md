# GSE302960 Visium → basic 输入（只读适配，不训练）

`tools/prepare_basic_visium.py` 对 tar 中一个明确指定的样本前缀进行两次顺序扫描，不解包到磁盘。仅支持三个字段、全部为 Gene Expression 的 features 表；只接受带标准表头的 tissue_positions 和列优先、行号严格递增、正整数非零条目的 Matrix Market coordinate integer general 格式。其他格式或次序安全拒绝。对目标四个 gzip 成员检查名称唯一、普通文件、各压缩大小不超过 512 MiB，解压文本矩阵不超过 1 GiB、每个注释表不超过 64 MiB、单行不超过 1 MiB。矩阵需完整读取并核对维度、条目数、顺序、重复坐标和 float32 精确表示；矩阵中的每个 barcode 必须与位置表中唯一的一行对应；位置表允许含矩阵之外的额外 barcode，但必须全部为 in_tissue=0，否则拒绝；额外数量及排除方式记录于 metadata。重复 feature ID 拒绝。文件扩展名要求 `.npz`，以独占创建方式写入，不覆盖现有文件。

默认选择 **最多** 100 个 in_tissue=1 的 spot 与 **最多** 100 个基因，均为有界块而非全部；spot 按 barcodes 文件中过滤后的顺序，基因按 features 文件原始顺序。`--spot-offset` 是 in-tissue 序列中的零基偏移；`--gene-offset` 是 features 中的零基偏移。显式指定 `--max-spots`、`--max-genes`，前者最多 2048、后者最多 50000，乘积最多 4,000,000；空块拒绝。输出 metadata 记录偏移、请求限额、总数及实际数量。选择不使用治疗应答或标签。

`x` 为原始计数的精确 float32 表示，稀疏格式中的隐式零属于已测量值，因此 mask 全为 true；不是标准化表达。feature key 为 `RNA:GSE302960_PANEL:` 加原始稳定 ID 的 URL percent 编码，不做跨库基因同一性合并，保留 `feature_ids` 和 `feature_names` 供审计；此命名空间不是已经审阅过的跨库映射。`barcodes` 与行一一对应。`pos` 依次为 `pxl_row_in_fullres,pxl_col_in_fullres`，单位为原图像像素，不是微米；额外 `array_pos` 为原始 array_row、array_col 格点索引。`group_ids` 仅包含当前明确样本前缀，不推断跨样本关系。patient 和 phase 为 unknown，不从样本名推断。

示例命令（输出目录须事先由用户建立，文件须不存在）：

```sh
PYTHONDONTWRITEBYTECODE=1 /data/conda/miniconda3/envs/yat_bc/bin/python tools/prepare_basic_visium.py \
  --archive /data/yat/BC/lung_cancer_GSE302960/GSE302960_RAW.tar \
  --sample GSM9114808_Durva_DU1_2_spatial --max-spots 100 --max-genes 100 \
  --spot-offset 0 --gene-offset 0 --output /path/to/new/output.npz
```

读取验证（不训练）：`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src /data/conda/miniconda3/envs/yat_bc/bin/python -c "from bc_model.basic_input import load_basic; d=load_basic('/path/to/new/output.npz'); print(d.x.shape, d.unit)"`。

测试：`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src /data/conda/miniconda3/envs/yat_bc/bin/python -m unittest discover -s tests -p test_prepare_basic_visium.py -v`。
