# 上游来源与本地副本

[来源清单](sources.yaml)区分两类证据。Git 只跟踪清单与本说明，不分发上游源树、模型权重、示例数据或试跑结果。

- `local_snapshot`：原登记的 14 份本地源树。外层保留原目录名和内部相对路径。`upstream_revision: null` 表示没有核实上游 Git 提交。`license_files` 仅列许可文件，不能代替许可审查。
- `external_record`：原[基准资产表](../history/BC_model/configs/benchmark_assets_v1.json)的 11 条仓外记录，以及本次基线清单新增的 39 条来源记录。`scope` 表示记录能说明的范围，`verified_here: false` 表示没有重新签收源树。新记录的 `snapshot_label` 是历史目录名，不是本机路径；`repo: null` 不表示不存在上游。`entry_sha256` 只绑定所列文件，不能替代仓库提交、完整源树指纹或许可。

`source_sha256` 是本地代码指纹而不是官方发布包摘要。对 `location` 下扩展名为 `.py .r .rmd .cpp .hpp .cc .h .cu .c .pyx`（忽略大小写）的文件，排除路径分量 `smoke_test weight __pycache__ .pytest_cache output results`。按相对路径分量排序，将每个文件的 SHA-256 小写十六进制、两个空格、POSIX 相对路径和换行拼接，按 UTF-8 再取 SHA-256。完整资产的逐文件校验另存于私有迁移记录。

新增适配代码放在 `methods/<method_id>/`，通过 `source_id` 关联，不能把“已登记”当作“已跑通”。

`baseline_snapshot` 固定来源版本及汇总清单摘要。`baseline_evidence` 按原 `model_id` 保留 48 项定位证据：有的共用代码，有的是未定位的配方、作者预测或评价工具。`entry_file`、`entry_symbol` 仅转录原件内的定位，不是平台入口。现有方法及状态只认[方法表](../methods/registry.yaml)。版本冲突、授权边界和协议关联见[基线复测说明](../docs/native_baselines.md)。
