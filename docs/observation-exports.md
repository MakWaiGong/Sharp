# 读取独立研究导出：小型 H5AD → MatrixView / TissueView

仅用于已获准的研究探索。它不是原始文件读取器、训练包、病例级权限系统或评分入口。默认没有许可，也不会扫描目录。PyYAML 足够运行原 SDK；使用这个读取器时在独立环境安装 `python3 -m pip install '.[h5ad]'`。不加载 Torch 或训练器。先看[如何取得并检查研究导出](handbook.md#10-按许可读取矩阵和空间坐标)。

## 调用示例（占位标识，无真实授权）

```python
from tme_lab import Lab

lab = Lab(config=trusted_research_config)
t = lab.data.read_observation(
    'toy', version=fixed_version, product_id='exp01',
    obs_ids=['s3', 's1'], feature_ids=['gene3', 'gene1'],
)
m = t.matrix(assay='rna', unit='spot', layer='counts')
xy = t.coordinates(unit='spot', frame='scan1', length_unit='pixel')
print(m.shape, m.source.product_id)
```

指定键会保留请求顺序；省略表示保留文件顺序。空选择、重复或未知键拒绝。非空间导出直接返回 `MatrixView`，不生成坐标。返回的 `source` 包含原研究 ID、版本、产品 ID 和实际验证过的文件摘要。以 `X` 或指定层原值交付，不进行标准化、模态合并或自动换算。

## 操作员准备的最小契约

仅接收受信发布者提前裁剪并检查过的独立文件。每个产品只含一个许可范围、测量、处理层以及至多一个场景，存放在 `data_root/processed/<dataset_id>/<product_id>/`。不得将未筛选的原始 H5AD、含敏感元数据的对象或指向真实原件的链接直接作为输入。不要改已经封存的候选目录。

- `observations.h5ad`：AnnData 编码；`obs`、`var` 具有唯一、非空的字符串索引；数值矩阵位于 `X` 或指定的 `layers/<layer>`。支持二维稠密和标准 CSR、CSC。每个稀疏行/列内不允许重复索引。空间坐标限定为与 obs 同序的 `obsm/spatial` 数值数组，形状为 N × 2，按 x、y 解释。
- `manifest.json`：顶层只接受以下字段。示例中的版本与摘要须由批准发布记录提供，不能直接照抄。

```json
{
  "schema": 1, "status": "approved_research_export",
  "dataset_id": "toy", "version": "<catalog_version>", "product_id": "exp01",
  "catalog_sha256": "<catalog.json SHA-256>", "h5ad_sha256": "<observations.h5ad SHA-256>",
  "assay": "rna", "unit": "spot", "layer": "counts", "value_unit": "count",
  "missingness": "masked",
  "spatial": {"scene_id": "slide_A", "frame": "scan1", "length_unit": "pixel"}
}
```

非空间时 `spatial` 为 `null`。`unit` 可为 `cell`、`nucleus`、`spot`、`bin`、`ROI`、`AOI`、`molecule` 或非空间的 `sample`；空间长度单位为 `um`、`mm`、`pixel` 或 `unknown`。使用 `masked` 时至少有一份 0/1 掩码：特征级 `var/measured` 或观测×特征 `layers/measured_mask`，两者同时存在时取交集。未测返回 `None`，实测零保留为零；`all_measured` 必须没有上述掩码。测量失败和训练遮挡等细分原因不能靠这个二值掩码推断。测得的非有限值、负计数、缺声明层或非法长度单位会被拒绝。`unknown` 表示尺度未知，可以原样读坐标，不能声称有物理尺度。

操作员为每个独立导出在可信的**研究配置**里登记一条 `observation_exports`，字段为 `dataset_id`（原 ID）、`version`、`product_id`、`sha256`（清单原始字节的 SHA-256）。禁止将通配路径或别名当作许可。每次调用重新核验配置、目录版本、非受控且已校验的研究状态、独立许可和两个摘要。只读候选即使误配许可也会拒绝。研究许可与 `training_approved` 是不同决定，不会启用训练；模型应继续使用隔离的任务视图。操作员必须在文件系统层实施访问隔离。

## 首版的边界与验收

文件上限 64 MiB，每轴上限 250,000 个键，选区最多 1,000,000 个值。为保证校验和解析使用完全相同的字节，先读入整个小包核对摘要，再选取矩阵子块；这不是大文件按需读取，也不是不可信文件沙箱。稀疏结构与缺失值只复核涉及的主轴和选区，不替代发布前的全量质控。图像、几何、Zarr、多场景筛选及批准真实数据仍需单独接入。

`python -B -m unittest discover -s tests -p 'test_h5ad.py' -v` 只生成合成资料。安装 AnnData、SciPy、pandas 后还会用真实 AnnData 写入器往返检查稠密、CSR、CSC 文件；依赖缺失的测试会明确跳过。
