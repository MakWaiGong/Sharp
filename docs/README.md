# TME_Lab 文档索引

**先读 [完整使用手册](handbook.md)**。如果只负责下载和入库，完成第 08 节并填写交接单即可，不需要接触训练、权重或评分。CLI 和 Python 有不同的可用范围，见[命令速查](handbook.md#16-常见问题和命令速查)。

| 接手角色 | 必读 | 配套材料 |
|---|---|---|
| 新成员 | [环境核对](handbook.md#02-第一次进入项目)、[离线演练](handbook.md#03-用合成文件练习一次) | [整体分工](organization.md) |
| 下载与整理 | [下载到回读](handbook.md#05-准备下载并保留日志) | [缓冲区说明](downloads/staging/README.md)、[日志格式](downloads/logs/README.md) |
| 研究人员 | [检索](handbook.md#09-检索研究并固定版本)、[矩阵与空间](handbook.md#10-按许可读取矩阵和空间坐标) | [H5AD 文件约定](observation-exports.md) |
| 方法与实验 | [预览](handbook.md#11-接入方法并预览实验)、[许可输入](handbook.md#12-获取任务输入和权重) | [方法](../methods/README.md)、[协议](../benchmarks/README.md)、[实验](../experiments/README.md) |
| 评价与分析 | [回执](handbook.md#13-提交预测并留存回执)、[统计与图](handbook.md#14-独立评价分析和作图) | [读出](../biology/README.md)、[评分](../evaluation/README.md)、[分析](../analysis/README.md)、[图件](../visualization/README.md) |
| 维护与交班 | [交接模板](handbook.md#15-协作版本和交接模板) | [配置模板](../configs/paths.example.yaml)、[兼容与回退](migration/README.md) |

## 专项参考

- [工程拓扑与快速检查](../README.md)
- [Home 与 Data：目录、运行、版本与回退](organization.md)
- [本机查询、许可与提交](local-api.md)
- [读取受控 H5AD 研究导出](observation-exports.md)
- [目录变化与兼容性](migration/README.md)
- [方法注册与独立运行约定](../methods/README.md)
- [TME-JEPA 的三阶段设计](../methods/tme_jepa/README.md)
- [结果范围与历史记录](results/README.md)

新研究沿用每个方法独立维护的原则。历史目录保存原型及其当时的实验口径，不是当前训练或临床准入证明。
