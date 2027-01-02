# 工程与资产使用指南

本页解释位置与版本。要从头操作，请看[完整使用手册](handbook.md)；[下载和人工入库](handbook.md#05-准备下载并保留日志)与[预测实验](handbook.md#11-接入方法并预览实验)不互为前置条件。

本仓是 Home 上唯一维护的工程。`data/`、`weights/`、`runs/` 是仓外的三个业务目录。部署使用可信的 `TME_LAB_CONFIG` 配置，或显式 `--config`，不硬编码服务器位置。使用 `configs/paths.example.yaml` 作为模板；不要发布本机配置、临床数据、缓存、逐例结果、第三方源码或权重。

## 查找资料

在仓根执行以下命令。第一个检查根目录形态及目录固定值；后两项只查研究级字段。命令不加载任何神经网络。`ROOTS` 指向管理员指定的只读候选配置，而不是数据目录。

```bash
python3 -B -m tme_lab layout
python3 -B -m tme_lab --config "$ROOTS" search --scope breast
python3 -B -m tme_lab --config "$ROOTS" describe breast_atlas_wu --version "$VERSION"
python3 -B tools/check_organization.py --config "$ROOTS"
```

`VERSION` 从相应配置的查询结果中获取并在实验前固定。`root_layout_ok=false` 表示该配置看到额外项、缺少入口或根结构异常，不能据此删掉额外目录。`layout` 仅查形态；最后一个工具只验收独立的只读候选，核对受信封印、三张表、全部原件链接及源身份，不会重算原始文件内容。旧版核验器仍只用于其原始布局。新配置必须独立保留其目录、组织清单和封印摘要，切勿从未审核目录自动生成授权。

```python
from tme_lab import Lab
lab = Lab()  # 每次操作重新核对配置；不缓存授权
batch = lab.data.search(scope='breast')
card = lab.data.describe('breast_atlas_wu', version=batch['version'])
```

`list/show` 保持原字段和旧 ID 口径。`data.search/describe` 在可选组织索引中同时识别规范 ID；`platform=` 是声明字符串筛选，不表示实际测量覆盖。`products` 仅为未核准引用，`scope_review` 表示位置分类与主分类不符。旧 ID 与规范 ID 不是两组患者。`lab.tasks.inputs`、`lab.weights.resolve`、`lab.runs.submit` 分别复用原 `inputs/weight/submit` 检查；授权始终以原标识和独立许可为准。研究和模型配置不开放计分。仅[独立评价端](../evaluation/README.md)可按冻结计划评分和复算。

单独批准的研究导出可用 [read_observation](observation-exports.md) 按观测和特征键读取。旧目录和只读候选没有此权限；模型不得共享研究配置。

## 按工作内容挑位置

| 责任 | Home 中维护 | 仓外保存 |
|---|---|---|
| 数据与测量 | `data_pipeline/`；格式与队列规则分开，`schemas/` 不绑定模型 | `data/raw/<scope>/<dataset_id>/`、`processed/<dataset_id>/<product_id>/`、`references/`、`restricted/` |
| 版本与任务 | `benchmarks/` 定义目标和信息预算；`experiments/` 编排方法与变体 | `data/manifests/releases/<version>/`、`splits/`、`targets/`；下载核查归 `downloads/` |
| 模型 | `methods/<id>/{src,scripts,configs,tests}`，上游原件按 `third_party` 清单追溯 | `weights/<weight_id>/<version>/` 只收正式登记的参数，模型检查点留本次运行 |
| 评分与解释 | `biology/` 定义公共读出；`evaluation/` 独立计分，`analysis/` 和 `visualization/` 比较、出图 | 名册、真值与逐例评分归评价侧；只发布获准的汇总与图 |

基线是实验角色。普通调整用方法配置和 Git；同一方法的不同阶段、折、种子和重试必须分别留证。`history/` 与外部源码不设为全局搜索路径。数据侧仍在更新的旧脚本只做离线源快照和去向登记，不改写、导入或执行，不能把拷贝当成可切换实现。

## 从 Fig. 4 到一次运行

```python
from pathlib import Path
from tme_lab import Lab
from data_pipeline.local import mapping, read
def spec(name):
    return mapping(read(Path(name).absolute()))
plan = Lab().tasks.preview(spec('experiments/paper/fig4/extra_spatial_value.yaml'),
                         spec('benchmarks/forecasting/early_localization_v1.yaml'),
                         spec('methods/registry.yaml')['methods'], fold='02', stage='test')
```

`preview` 只列出三种互不合并的特征白名单，不能当成模型已获准。实际 v1 每个研究、版本、任务和方法只有一个授权键，不能把多个变体塞入同一包。未来发布独立变体包时，还必须固定折、阶段、数据产品、协议摘要、预处理与许可，再采用下一版提交格式。

当前 `runs/<run_id>/submission.json` 由 v1 提交一次性创建；保留失败行，回执另存，`scored=false` 永远不是成绩。新运行规范另用独立 ID，按需保存 `manifest.json`、`config.resolved.yaml`、`environment/`、`logs/`、`fit/`、`checkpoints/`、`predictions/`、`submission/`、`artifacts/`；这不是让 v1 预建目录的指令。清单关联实际代码、配置、协议、输入、方法、变体、折、种子、预算、权重及回执。重新制图可引用原有汇总表，不需重训。

## 更新和回退

1. 新增资料先在隔离根生成清单，按研究 ID 去重；保留来源、日期、分子类型、测量粒度、单位与缺失原因。来源工作区仍在变化时，只登记未核准的版本目录，不读其矩阵、不发布其样本级字段。产品清单不是数据副本，标记有冲突的条目必须先复核。
2. 先验新旧索引、差异、挂载和权限，再独立审批真实输入、训练和评分。切换配置不等于迁移原件；没有根目录软链接、没有宽松回退。候选未替代原配置时，停止显式选用它即可退回旧入口。
3. 代码回退先停新写入，按变更单核对当前摘要。只恢复与备份完全对应且此后未再修改的文件，新文件另行保留；目录、代码或写入者发生变化时停下核查，不得用整仓覆盖、强制重置或删除 BC 来回退。
