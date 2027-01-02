# Benchmark 建设与审阅

[平台工作台](../PLATFORM.md) · [项目规范](../.agents/skills/tme-lab-platform/SKILL.md) · [科学判断](../.agents/skills/tme-lab-platform/references/research.md) · [任务模板](../.agents/skills/tme-lab-platform/templates/task.md)

**本流程只适用于论文驱动的接入候选。** 普通工程修改、只查 SDK、单项资料核对不需要做整套论文验收。未批准前不改正式规则或登记。没有方法和成绩也可以建设 Benchmark，不为通过验收虚构成员、成绩或审批。

## 九项门槛

| 键 | 审阅人检查什么 |
|---|---|
| `scope` | 正文、全部官方附件、修订与设置逐件清单，实读出处、任务归属、纳入和未覆盖分母 |
| `data` | 已有资产去重、版本、许可、摘要依据、格式、实读、身份与预处理证据 |
| `split` | P1–P4 或固定评价集、成员与角色、映射、同源及跨库泄漏、真值保管 |
| `source` | 适用公开源码、固定版本、许可、上游与适配差异；已知公开但未取得不是未公开 |
| `metrics` | 公式、方向、并列、分母、阈值、聚合、容差、差分样例、所有适用对照与原印精度 |
| `figures` | 正文及附件逐面板 A–E、选样与对照、数值核对和导出；说明新结果验证与原图重现的区别 |
| `api` | 数据与独立评测两类 API；获准真实输入配公开参考或标注模拟的提交，覆盖校验、拒收、计分与适用导出。纯合成不能判真实就绪 |
| `docs` | 13 节拟合并页、来源、协议版本、成绩分表、五维结论和单独准入状态 |
| `rehearsal` | 与目标基线相同的隔离副本验证、逐文件摘要、回归、反向恢复、冲突及未测项 |

## 如何准备

只在已获准的**仓外审阅目录**下准备一个独立包。沿用[下载缓冲和日志](../data_pipeline/README.md)，不新设下载区。真实数据、权重、授权配置、私有名册、预测及真值不放进代码审阅包；相应迁移由保管端单独审批。以下模板复制到包根，不能原样当成证据。

1. [acceptance.md](../.agents/skills/tme-lab-platform/templates/acceptance.md)：逐协议和数据版本写覆盖、证据、限制、申请范围与回退。来源记录参考[收件表](../.agents/skills/tme-lab-platform/templates/incoming.md)，文献原报参考[成绩表](../.agents/skills/tme-lab-platform/templates/reported.tsv)。
2. [gates.tsv](../.agents/skills/tme-lab-platform/templates/gates.tsv)：九个键各一次。`PASS` 必须给出 `evidence/` 内非空文件、SHA-256 和说明；`PARTIAL` 或 `BLOCKED` 可缺证据，若提供须配对校验。无关子项写依据，禁止直接删除整项。多范围按必需项中最低状态汇总。
3. [migration.tsv](../.agents/skills/tme-lab-platform/templates/migration.tsv)：`staging/` 内每个源文件恰好一行，路径相对包根；目标相对工程根。`copy` 新目标，旧摘要为 `-`；`replace` 原目标必须匹配旧摘要且内容有变化；`reuse` 原目标和来源摘要一致；`hold` 只保留，目标和旧摘要均为 `-`。禁止目录通配、链接、本机配置、历史记录、私有内容或仓外目标。至少一个非 hold 目标。

仅在获准检查该包后，从工程根使用已核实的解释器执行：

```bash
python3 -B -S .agents/skills/tme-lab-platform/scripts/check_acceptance.py "$PACKAGE"
```

`PACKAGE` 是仓外包的真实绝对目录。退出 0 为 `READY_FOR_REVIEW`，1 为 `PARTIAL` 或 `BLOCKED`，2 为文件、摘要、路径或格式不合规。**全部结果均为 `approved=false`。** 工具只核材料和拟议代码目的地，不核科学真实性、授权、真实数据或数据库状态，不执行复制或迁移。审批前再次核对基线，差异须重新审阅。
