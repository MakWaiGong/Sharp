# TME_Lab · 工程接管

仅限 TME_Lab，适用于主 Agent、子 Agent 及独立审阅者。第一次实质操作前加载 `tme-lab-platform`，核对 `tme-lab-platform@1.0.0`。如果工具不可用或未发现，直接读取[仓库内完整正文](.agents/skills/tme-lab-platform/SKILL.md)。只看到名称、摘要或旧对话不算加载。以宿主上级规则和本次授权为先。

先看[平台工作台](PLATFORM.md)和[使用手册](docs/handbook.md)。任务、方法和实验各有唯一来源，不另建平台或维护第二份状态表。零已接入方法和零批准协议是合法状态，不能把计划条目当成果。

1. **确认现场。** 在实际主机确认主机名、Git 根、分支、提交和 `git status --short --branch`。核对解释器和依赖。保留未跟踪文件及他人修改；存在冲突、授权不明、工作树与审阅基线不符时暂停相关写入。不要自行切环境、安装、清理或重置。
2. **先看现状。** 在可信 Git 根先执行 `python3 -B -S .agents/skills/tme-lab-platform/scripts/preflight.py`，再按[环境指南](.agents/skills/tme-lab-platform/references/runtime.md)核对环境。运行 `python3 -B -m tme_lab overview` 和 `python3 -B -m tme_lab check`，查调用方、实现和测试。查询、预览及检查不下载、执行方法、读私测真值或产生运行目录。只读咨询不构成修改授权。
3. **保持分工。** 数据端给出获准视图，方法只交预测；协议决定评价范围，实验只选择方法和变体。公共接口不能加载模型、第三方实现或历史训练代码。保留旧版语义；改变计量、分母、信息或授权边界时单独审议版本。
4. **分层验证。** 先测改动模块和拒收样例，再按[第 02 节](docs/handbook.md#02-第一次进入项目)做回归。区分协议状态、工程证据、实际运行和科研结论。只用合成样例的测试不等于真实任务验收。不可通过放宽检查消除失败。
5. **交接。** 给出变更文件、基线、验证范围、跳过原因、缺口和回退办法。候选修改在独立副本演练，获准后再按清单接入。正式数据、协议准入、训练、提交到版本库与对外发布分别确认，不因检查通过自动执行。

论文候选遵循[入库规范](benchmarks/INTAKE.md)。普通维护、协作分派与冷启动检查见[交接规范](.agents/skills/tme-lab-platform/references/handoff.md)。只检查一批提交时止于 `check-batch`；`score` 和 `replay` 均需评价端授权且会读取真值。
