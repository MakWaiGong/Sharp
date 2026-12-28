# 数据工程

新成员先做[离线演练](../docs/handbook.md#03-用合成文件练习一次)。实际工作按[下载](../docs/handbook.md#05-准备下载并保留日志) → [完整性检查](../docs/handbook.md#06-下载中断和完整性检查) → [人工解析](../docs/handbook.md#07-把原件整理成可用的数据) → [写库和回读](../docs/handbook.md#08-写入自己的数据库并回读)操作。研究导出是另一条流程，不是个人库入库的必选步骤。

输出有来源和测量单位的标准观测，不把平台差异当作生物学差异。代码仓只保存格式定义、转换程序及非敏感注册信息。主机路径见[配置模板](../configs/paths.example.yaml)。

## 下载只需要两个位置

在配置的 `data_root` 下，下载文件放 `downloads/staging/<批次>/`，下载日志放 `downloads/logs/<批次>.log`。可以直接指定这两个位置，也可在仓根执行 `python3 -B -m tme_lab prepare-download 20261228_batch01` 或调用 `lab.data.prepare_download('20261228_batch01')` 创建并返回 `directory` 和 `log`。批次名用字母或数字开头，可含 `-`、`_` 和单点；续传沿用原名，新下载换名。

由下载工具把文件写到 `directory`，把输出追加到 `log`，不要在日志中记录凭据或带密钥的链接。重复准备同一批次不会清空已有文件或日志。命令不联网、不自动解析、入库或清理；下载好后自行整理并写入自己的数据库。只读候选不接受该操作。

现场说明的仓内版本：[缓冲区](../docs/downloads/staging/README.md) · [日志区](../docs/downloads/logs/README.md)。清点批次只统计批次目录和对应 `.log`，不要把说明文件算作数据或任务。不要在已有封存目录中替换核验规则。

## 数据处理分工

| 职责 | 放置内容 |
|---|---|
| `registry/`、`schemas/` | 数据版本、平台、特征字典及组织观测、患者关联、预测提交对象的定义 |
| `adapters/`、`datasets/` | 前者处理测量平台格式，后者解释队列特有的治疗臂、病灶和活检时窗 |
| `quality_control/`、`preprocessing/` | 区分实测零、未测、失败、未取材；所有需要拟合的变换限训练侧 |
| `spatial/` | 坐标轴、微米标尺、有效面积、边界及分视野距离；不跨无配准切片连边 |
| `pairing/`、`splits/` | 按实测粒度配对，患者所有样本同折，核查跨库重复、预训练暴露和平台留出 |

上述为实现边界，按需增设文件。[registry](registry/__init__.py) 处理固定摘要的目录与独立研究许可；[adapters/h5ad](adapters/h5ad.py) 读取已裁剪、已核准的小型研究导出；[schemas](schemas/__init__.py) 提供带键矩阵和单场景视图。详见[读取契约与限制](../docs/observation-exports.md)。研究视图不能替代模型许可包，不会自动打开浏览索引中的产品、临床表或原始目录。模型仅获按阶段核准的任务输入，评测端另持留出真值。

**交接例**：`sample_id + section_id + fov_id + cell_id` 标识一个局部细胞；患者关联不能证明跨期仍是同一个细胞。没有物理尺度时不能按微米计算肿瘤邻近。混合 spot 不能充当单细胞标记与位置关系的真值。
