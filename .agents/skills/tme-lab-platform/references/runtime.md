# 主机与环境核对

在实际执行主机、可信的 Git 根操作。先检查仓内脚本来源，再执行。命令只报告公开工程信息；实际路径和未脱敏日志仅在团队受控环境留存。

```bash
hostname
git rev-parse --show-toplevel
git --no-optional-locks status --short --branch
python3 -B -S .agents/skills/tme-lab-platform/scripts/preflight.py
python3 -B -c 'import sys,yaml,tme_lab;print(sys.executable,sys.version_info[:3],yaml.__version__,tme_lab.__file__)'
```

`preflight.py` 只用标准库和 Git，必须在真实根执行。需要核定目标时传入事先由负责人给出的 `--expect-host`、`--expect-branch`、`--expect-head` 或 `--expect-python`，不得从待核现场临时生成期望值。新仓无提交会显示 `head=null`；不能替代正式交付基线。返回 `grants_write_access=false`。分支与上次不同、他人改动重叠或预检失败就先暂停受影响工作。

| 用途 | 最小前提 | 不表示 |
|---|---|---|
| 源码、治理检查 | Python ≥3.10，PyYAML 6，根目录可读 | 数据盘、训练器或显卡可用 |
| 研究导出 | 另核 h5py、NumPy 和独立导出授权；写入器互操作另需对应依赖 | 可以作为模型输入 |
| 训练或推断 | 按方法明确批准的主机、解释器、依赖锁、硬件、数据版本、资源上限 | 已完成评价或允许读真值 |
| 评价端 | 独立账号与挂载，专用配置、冻结范围与外部回执 | 配置字段本身实现 OS 隔离 |

切换主机或执行角色，重新核对解释器绝对路径、`sys.prefix`、依赖、容量和读写权限。不得从另一台机器照抄环境，不自动借用系统环境或安装依赖。缺件时报影响和可验证部分。不要为了证明接管成功调用 `prepare-download`、`submit`、`score` 或 `replay`。

平台配置优先级、仓外资产目录和写入语义见[使用手册](../../../../docs/handbook.md)。工作区只保存公开规则与模板，不把真实配置、运行记录、逐例数据、密钥或权重带入 Git。
