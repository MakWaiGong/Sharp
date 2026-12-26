# 归档｜随机初始化的前向诊断

> 下文为历史运行记录。原命令已不再默认执行；工程复现需单独授权并显式选择 --legacy-replay。现行定义与结果见[科学任务协议](TASK_PROTOCOL.md)和[统一评测](BENCHMARK_RESULTS.md)。


## 空间域任务不要求人工生物先验

最小真正空间输入：

1. 表达／测量矩阵 `X[N,F]`，明确已有变换，不猜测 counts 或重复归一化。
2. 唯一特征轴 `feature_ids/feature_keys[F]`，保留 assay 命名空间；局部浅测 ID 不代表跨研究统一 ID。
3. 测量掩码 `[F]` 或 `[N,F]`；测量值为 0 不等于缺失。
4. 同一观察单位对应的真实二维坐标 `pos[N,2]`，声明轴与单位。像素／网格可用于图计算，但不是微米距离。
5. 多切片或多 FOV 的组键；不能跨不相干坐标系连边。样本及 unit ID 用于追溯。

不需要提前提供真实空间域类别、病理区域标签、marker 列表、细胞类型标签、细胞比例、配体—受体表或 H&E 图像。当前自有核心模型可设 `use_pi_branch=False`，pi/LR/U 全部为 None；不填均匀比例、零通讯或伪造标注。

`n_regions` 是可交换的潜在区域槽数量，邻居数／距离和网络层数也是超参数，不是已知生物真值。本次使用 4 个槽、d_model=16、各栈1层、k=4，仅为小型管线检查，不证明组织有4种域。正式训练的超参数只能依预定训练／验证策略选择。

可选信息与具体形式：
- 人工病理区域：逐 unit 的 `sample_id, unit_id, region_label` 及标注来源；用于有监督训练或独立评价，不能把测试标签作为输入。
- marker 程序：程序名、带命名空间的特征列表及来源；可辅助解释／预定义读出，不是识别空间域的必要条件。
- 细胞组成先验：`[N,K]` 非负、有效行和为1的比例矩阵、K类名称、unit对应、来源／置信度；不是把 abundance 原值直接当比例。
- 配体—受体信息：有版本的配对表和可核实的表达／细胞类型映射；核心通讯先验接口为 `[N,K,K]`，还需要兼容 pi。缺失时通讯输出关闭，不影响空间域浅测。
- 若以后使用图像模型：切片图像及其与表达坐标的变换／缩放；当前核心 A 不要求图像。

## 本轮只前向，不训练

脚本：[three_task_forward_smoke.py](../tools/three_task_forward_smoke.py)。

- 每个任务创建独立随机初始化模型；显式 eval、禁梯度、inference_mode、CPU断言。
- 无 optimizer、loss、backward、检查点加载或保存。
- 前后比较模型所有 state_dict 参数、缓冲区与配置；检查无梯度、有限值及分支门控。
- 输出目录必须不存在；源文件前后做SHA256核对。真实值只作明确浮点转换，不拟合预处理参数。
- 不创建正式split，不读取医院数据，不报告准确率、AUROC等性能，也不把随机输出解释成生物域、治疗效应或临床概率。
- 本轮不走要求已冻结正式split的任务基准入口；这是用户授权的开发诊断，不是对未见患者的评估，不等于绕过正式训练的隔离要求。

## 三个输入和输出

- **A**：GSE302960 既有小块中前64位置×64特征，真实图像像素坐标。保留 patient/phase=unknown，只作已观察组织的空间描述。`BCModel.forward` 输出区域概率 `[64,4]`；无细胞先验或条件分支。
- **B**：GSE249568 同一病例前8个治疗前ROI及前8个 tepotinib-treated ROI，各取相同前32个来源特征。原值尺度未知且不是整数counts；float64转float32有舍入，不额外归一化。只有pre进入 `VirtualBCModel.forward`；post单独检查可读性和特征一致性，不作预测输入或性能评价。预期输出逐基线ROI表达／标准差 `[8,32]` 及潜在描述分布 `[8,4]`；两者含义不同。无坐标，不输出空间指标或几何；前后ROI没有逐项配准。
- **C**：HCC历史 patient_70 fold中列入train的患者85／内部85568，样本cytassist_85_pre。使用既有log1p缓存前64位置×32特征，不重复log。`BCModel.forward_patient` 产生一个患者级标量；真实响应标签不传入前向、不评价／阈值化。历史fold里的train不代表该人从未在其他旧fold中被测试。

三条链路的特征轴为来源局部浅测轴，不证明一个已训练检查点已能跨全部平台直接迁移。实际结果以 [隔离结果目录](/data/yat/BC/output_base/three_task_forward_smoke_20261208_01/results/) 的 report.json 为准；NPZ输出均标记 UNTRAINED，不是模型权重。

## 复现

在 `/home/yat/BC_model` 下，指定一个尚不存在、父目录已存在的新输出目录：

```bash
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
/data/conda/miniconda3/envs/yat_bc/bin/python -B tools/three_task_forward_smoke.py \
  --output /path/to/new_output_directory
```

真实训练仍需全量来源适配、训练／验证／测试隔离、数值尺度／特征语义核对及相应监督；前向跑通不能替代这些工作。
