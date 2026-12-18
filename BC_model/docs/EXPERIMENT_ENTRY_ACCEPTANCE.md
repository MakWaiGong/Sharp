# 归档｜旧版实验入口验收

> 下文只记录当时做法，旧任务代号、划分和授权不适用于当前实验。现行定义与结果见[科学任务协议](TASK_PROTOCOL.md)和[统一评测](BENCHMARK_RESULTS.md)。


本轮在 `feature/spatial-remodeling-metrics` 使用 `/data/conda/miniconda3/envs/yat_bc/bin/python` 实现新增接口；未训练真实数据、未导出真实蛋白表达、未读取医院或测试结局，未更改环境依赖。仅有合成夹具优化和检查点测试。此前已有未提交工作保留，本轮未提交或推送。

## 交付

- `src/bc_model/c_development.py`、`tests/test_c_development.py`、`docs/C_DEVELOPMENT_ENTRY.md`：固定GSE来源R/NR基线开发接口。元数据预检不打开NPZ、不拟合；保留18训/4验与原18训练内的3折，保护名单检查，明确授权fit后才允许按固定CPU预算拟合BC或weakC并重载验证。旧模型、旧完整split计划不复用、不造假test标签。C从头训练，源X尺度未知不重复log1p；固定20轮/100步上限、dropout0.1、seed0，真实训练仍待用户批准。
- `src/bc_model/summary_b.py`、`tests/test_summary_b.py`、`docs/SUMMARY_B_ENTRY.md`：TONIC独立患者统计量接口。固定23候选/15测试保护/16冲突，面板须明确确认。静态提取 `export_train_input` 需单独准备授权，按候选/层级/时点/通道过滤后才转换数值；来源完整哈希含共享文件字节，但不导出或数值转换保护行。fit使用隔离训练文件、明确授权与元数据/面板/代码/数据hash绑定，三项对照identity、训练平均delta及ridge-delta；5外层×3内层，50次ridge（无最终重拟合），训练内拟合缩放与缺失处理，目标不插补。

TONIC不是原细胞级BC B的适配：只评价患者均值变化的统计基线，不生成伪细胞，不把方差当预测不确定性。若需我们的BC B同场比较，仍应选择真实逐单位输入适配或经明确设计的summary预测头。该模型决定不能由基线入口隐式替代。

## 独立验收

1. 新入口单独运行：124 passed（C 61 + TONIC 63），均为合成数据。
2. 两入口与联合数据/训练/旧CLI/弱监督训练及推理合成回归：221 passed，35条已有零元素张量初始化警告，无失败。
3. 真实C元数据-only preflight：18train/4validation，纯身份保护表6个records无交集；内层11/7、12/6、13/5，只含原18训练患者。payloads_read=0、preprocessing_fitted=false、model_fitted=false。
4. 真实TONIC metadata-only preflight：23train候选/15protected/16hold，5outer/3inner，fit_performed=false、panel_confirmed=false、ready_for_fit=false。正确不放行真实拟合。
5. Git当前功能分支核实；已有tracked源代码diff空白检查通过；未改变已有训练/测试分区。两子任务后台测试作业均结束并收集。

回归命令（仅合成测试）：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:/home/yat/cross_platform/STAIG-main /data/conda/miniconda3/envs/yat_bc/bin/python -m pytest -p no:cacheprovider tests/test_c_development.py tests/test_summary_b.py tests/test_joint_data.py tests/test_joint_training.py tests/test_joint_entrypoint.py tests/test_weak_joint_integration.py tests/test_weak_cli_contract.py tests/test_weak_inference.py -q
```

## 执行前仍需确认

- 两入口存在不等于获得真实训练许可；C每次fit和TONIC准备/fit均有独立门槛。
- TONIC主生物通道暂定38项，技术Au/Fe/Noodle排除，ChyTr注释未确认不得默认纳入。用户确认面板后才静态生成隔离训练文件，再按批准预算拟合。
- TONIC无OS级10分钟/2GiB硬限额；单线程和次数有约束，运行时资源限制需外层执行器设置。C每次有步数/轮次上限，但跨运行总次数需审批和账本，不能自动扩增搜索。
- C当前每患者一个历史小块，不能据此宣称多块MIL优势或全转录组性能。新入口提供BC/weakC训练路径，不包含自动的整组基线调度或医院外评。
- 历史公开数据及面板的盲法局限、潜在患者重叠、端点真实临床定义仍保留；软件检查不能证明临床身份/标签真实性。
