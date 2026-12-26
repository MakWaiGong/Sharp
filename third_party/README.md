# 上游来源与本地副本

[来源清单](sources.yaml)区分两类证据。Git 只跟踪清单与本说明，不分发上游源树、模型权重、示例数据或试跑结果。

- `local_snapshot`：本次归档的 14 份本地源树。外层保留原目录名和内部相对路径。`upstream_revision: null` 表示没有核实上游 Git 提交。`license_files` 仅列许可文件，不能代替许可审查。
- `external_record`：从已有的[基准资产表](../history/BC_model/configs/benchmark_assets_v1.json)转录的 11 条仓外来源记录，本次不读取外部源树。`scope` 表示曾登记的范围，`verified_here: false` 表示此轮没有重新签收。

`source_sha256` 是本地代码指纹而不是官方发布包摘要。对 `location` 下扩展名为 `.py .r .rmd .cpp .hpp .cc .h .cu .c .pyx`（忽略大小写）的文件，排除路径分量 `smoke_test weight __pycache__ .pytest_cache output results`。按相对路径分量排序，将每个文件的 SHA-256 小写十六进制、两个空格、POSIX 相对路径和换行拼接，按 UTF-8 再取 SHA-256。完整资产的逐文件校验另存于私有迁移记录。

新增适配代码放在 `methods/<method_id>/`，通过 `source_id` 关联，不能把“已登记”当作“已跑通”。
