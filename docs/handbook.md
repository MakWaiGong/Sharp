# TME_Lab 使用手册

适用范围：当前 TME_Lab 工作树。基础 SDK 源自 `feature/unified-data-sdk` 的 `4b2fe04`，任务查询需使用含 `tasks` 子命令的版本。示例在 Linux / Bash 下使用。下文把**已实现的命令**、**人工操作**和**尚未接通的能力**分开说明。

> **只负责下载？** 阅读第 02、04、05、06 节即可。平台只替你准备一个下载目录和一个日志文件。下载完成后，你自行解析、写入自己的数据库并回读。无需先运行模型，也不必搭建额外的数据库服务。

## 01 先选你要做的事

**轻量级数据 SDK，渐进式接口设计。** 你可以只用其中一个功能。数据结构、模型和实验方案还在变，先约定交接时必须说清的来源、版本、观测单位和使用权限。分析用表格、矩阵还是图，训练用什么框架，由研究者决定。

| 我现在的任务 | 从这里开始 | 做到哪里可以交接 |
|---|---|---|
| 第一次登录，确认能否工作 | [02 环境](#02-第一次进入项目) → [03 离线演练](#03-用合成文件练习一次) | 能看到命令帮助，合成断点文件和日志在第二次准备后仍存在 |
| 查原生 Benchmark、核对历史成绩 | [按问题查范围](native_task_map.md) → [操作与合成演练](native_benchmarks.md) → [证据表](score_evidence.md) | 分清可评价范围与输入资源，取得定义和摘要；无批准即停在合成演练 |
| 新下载、续传或接手半成品 | [04 位置](#04-找到正确的目录和配置) → [05 下载](#05-准备下载并保留日志) → [06 验收](#06-下载中断和完整性检查) | 实收清单与来源对得上，日志说明了缺项和下一步 |
| 整理成数据库记录 | [07 解析](#07-把原件整理成可用的数据) → [08 入库](#08-写入自己的数据库并回读) | 能按同一批次读回，键、行数、抽样值和缺失状态一致 |
| 只想找研究或看一份授权矩阵 | [09 查询](#09-检索研究并固定版本) → [10 研究读取](#10-按许可读取矩阵和空间坐标) | 确认研究、版本、产品、观测单位和坐标系，不越权读取 |
| 接入方法、准备实验和权重 | [11 方法](#11-接入方法并预览实验) → [12 输入与权重](#12-获取任务输入和权重) | 能讲清每个变体可用字段；有许可时输入和权重均核验通过 |
| 提交结果、独立评价、做图 | [13 提交](#13-提交预测并留存回执) → [14 评价](#14-独立评价分析和作图) | 能从图表追溯到汇总、回执、运行与输入版本 |
| 接班、排错或更新文档 | [15 交接](#15-协作版本和交接模板) → [16 排错](#16-常见问题和命令速查) | 列明已做、未做、阻塞项和可恢复位置 |

### 三条路径不是一条强制流水线

```text
资料整理   获准来源 → 下载缓冲 + 日志 → 人工核对、解析 → 自有数据库 → 回读
研究探索   研究目录 → 独立获准的研究导出 → MatrixView 或 TissueView → 分析
预测实验   冻结协议 → 许可任务包 + 许可权重 → 方法运行 → 提交 → 独立评价
```

下载完成不自动更新研究目录；数据库有记录不代表模型可以使用。测量研究可以直接分析获准观测，不需要伪造一次预测实验。

### 怎么判断自己是否可以继续

- **可直接练习**：帮助、仓库结构检查、合成测试、静态实验预览。无需患者资料、真实权重或 GPU。
- **需要本机配置或单独许可**：批次准备、研究查询、H5AD 读取、任务输入、权重定位和提交。管理员按用途给配置，不把管理员配置传给模型。
- **由人或其他系统完成**：实际下载、来源确认、解析、数据库写入、生产授权、训练和正式发布。独立评价须由保管方准备冻结材料并显式调用第 14 节入口。这里没有一键跑完整个课题的命令。

## 02 第一次进入项目

### 先确认你打开的是代码仓

请维护者提供仓库位置、可用 Python 环境和你负责的工作范围。进入 **TME_Lab 仓库根目录**，不是上层工作区、数据盘、历史模型目录或某个方法的 `src/`。下文所有相对路径均从仓根起算。

```bash
git rev-parse --show-toplevel
git branch --show-current
git log -1 --format='%h %s'
git status --short --branch
python3 -B -c 'import sys, yaml, tme_lab; print(sys.executable, yaml.__version__, tme_lab.__file__)'
python3 -B -m tme_lab --help
```

**成功标志**：导入位置指向当前工程的 `tme_lab.py`；帮助中包含 `prepare-download`、`search`、`describe` 和 `tasks`。共享仓有未提交工作时，先问负责人，不要自己切分支或重置。新克隆可能只有 `main`，也不会带本机许可配置。

### 环境怎么选

| 用途 | 依赖 | 检验方式 |
|---|---|---|
| 帮助、查目录、准备下载、静态预览 | Python 3.10+、PyYAML 6.x | 上面的导入与帮助正常 |
| 已授权小型 H5AD | 另需 h5py 与 NumPy | 在个人隔离环境可按项目依赖安装 `python3 -m pip install '.[h5ad]'` |
| 测写入器互操作 | 另需 AnnData、SciPy、pandas | 查看 `test_h5ad.py` 的往返测试是否实际执行 |
| 各研究方法 | 按具体方法固定解释器与依赖 | 仓库测试通过不代表方法环境就绪 |

在已配置的服务器上优先使用现有环境，不要为跑示例升级全局依赖。新环境安装基础 SDK 可在仓根执行 `python3 -m pip install .`；不需要安装所有算法。源码方式使用 `python3 -B -m tme_lab`，安装后也可用 `tme-lab`。本文统一使用前者，避免命令指到旧环境。

### 不接触真实数据的自检

```bash
python3 -B tools/check_layout.py
python3 -B -m unittest discover -s tests -v
```

`check_layout.py` 和 `python3 -B -m tme_lab check` 共用离线检查：核对工程约定、仓内预测协议与实验计划的引用、公共层静态导入，不验证真实数据。测试结尾看 `FAILED`、`ERROR` 和 `skipped`，不要只看最后一个 `OK`。记录解释器、提交、实际通过数和跳过原因。示例实验显示 `pending` 是预期结果，不是启动失败。

## 03 用合成文件练习一次

> **首次接手推荐先做这一节。** 在仓根直接运行下方整段。只在新建的系统临时目录写入虚构文件，既不联网，也不使用本机真实配置。结束时只自动移除这个练习创建的临时目录；正式批次不会被自动清理。

```bash
python3 -B - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
import csv, json
from tme_lab import Lab

with TemporaryDirectory(prefix='tme-practice-') as tmp:
    root = Path(tmp).resolve()
    (root / 'data' / 'downloads').mkdir(parents=True)
    cfg = root / 'practice.yaml'
    cfg.write_text(json.dumps({'data_root': str(root / 'data')}), encoding='utf-8')
    lab = Lab(config=cfg)
    batch = 'demo_001'
    paths = lab.data.prepare_download(batch)
    folder, log = Path(paths['directory']), Path(paths['log'])
    part = folder / 'table.tsv.part'
    part.write_text('id\tvalue\nA\t0\n', encoding='utf-8')
    with log.open('a', encoding='utf-8') as out:
        out.write('demo_001 interrupted\n')
    assert lab.data.prepare_download(batch) == paths
    assert part.read_text(encoding='utf-8').endswith('A\t0\n')
    assert 'interrupted' in log.read_text(encoding='utf-8')
    with part.open('a', encoding='utf-8') as out:
        out.write('B\t\n')
    with part.open(encoding='utf-8', newline='') as src:
        rows = list(csv.DictReader(src, delimiter='\t'))
    assert len(rows) == 2 and {r['id'] for r in rows} == {'A', 'B'}
    values = {r['id']: None if r['value'] == '' else int(r['value']) for r in rows}
    assert values == {'A': 0, 'B': None}
    with log.open('a', encoding='utf-8') as out:
        out.write('demo_001 checked rows=2 missing=1\n')
    print('PASS:', batch, values, 'log_lines=', len(log.read_text().splitlines()))
PY
```

成功输出为 `PASS: demo_001 {'A': 0, 'B': None} log_lines= 2`。这里用追加一行来模拟断点后的数据，不验证外部服务器是否支持续传；真实文件不能因为名字像这个例子就直接解析 `.part`。示例还没有写入任何数据库。

## 04 找到正确的目录和配置

### 一份内容只在一个地方维护

| 位置 | 用途 | 不应存放或执行的内容 |
|---|---|---|
| Home 代码仓 | SDK、转换程序、方法、实验设计、测试、公开文档 | Git 不收本机配置、原始数据、患者表、权重和运行日志 |
| `data_root/downloads/staging/<批次>/` | 下载中的文件、断点和刚完成的原件 | 不直接给模型读取，不默认永久保存 |
| `data_root/downloads/logs/<批次>.log` | 同批次每次尝试及脱敏后的结果 | 密钥、签名 URL、患者标识、完整临床输出 |
| `data_root/raw/`、`references/`、`restricted/` | 已登记来源、参考资源、受控记录 | 不沿引用覆盖原件；受控记录不等于原件入口 |
| `data_root/processed/`、`manifests/` | 经发布的派生产品与来源版本记录 | 不把下载半成品塞进已封存目录 |
| `data_root/splits/`、`targets/` | 经批准的划分资料、任务输入包 | 不把留出真值混入模型可见输入 |
| `weights_root/`、`run_root/` | 可复用参数；单次运行及提交 | 两者不要重叠，也不放进代码仓 |
| 你的数据库 | 自行定义记录、检索和维护方式 | 不假定 SDK 已能自动连接或同步 |

### 配置怎么选

优先级是显式 `--config` 或 `Lab(config=...)`，其次是 `TME_LAB_CONFIG`，最后是**当前工作目录**下的 `configs/paths.local.yaml`。`TME_LAB_ROOT` 不是这里的配置开关。`--config` 必须放在子命令前。

```bash
CFG="$PWD/configs/paths.local.yaml"
CAT="$PWD/configs/organization.local.yaml"
```

`CFG` 是管理员提供的日常配置示例，`CAT` 是可选的只读候选配置。变量仅在当前 Bash 会话有效。两者不在 Git 中，换机器要重新确认。实际名字不同时替换为管理员提供的绝对路径。只读候选可以查目录，不能创建下载批次、打开研究导出或当作运行授权。

`data_root` 指向 `data/` 本身，`weights_root` 和 `run_root` 指向其同级目录；`benchmark_root` 指向代码仓的 `benchmarks/`。根应是真实绝对路径而非软链接。模板 `configs/paths.example.yaml` 中的空值和空许可不代表可用配置。下载只需获准写入已有 `data_root/downloads/`；其他操作有各自要求。

## 05 准备下载并保留日志

### 开始前

先记下来源的公开登记号、发布版本、预期文件名和数量、提供方大小或校验值、使用范围。确认目标挂载、空间、目录写权限，查同事是否已在下载同一批。批次名推荐“日期_来源简称_序号”，例如 `20261228_demo_01`。用英文字母或数字开头，后接英文字母、数字、下划线、短横线或单点，最多 128 字符，不以点结尾，不含连续点、空格、斜杠、个人信息。不要用 `README.md` 等保留文件名。

### 方式一：命令行，返回两个位置

```bash
BATCH=20261228_demo_01
python3 -B -m tme_lab --config "$CFG" prepare-download "$BATCH"
```

```text
directory → <data_root>/downloads/staging/20261228_demo_01/
log       → <data_root>/downloads/logs/20261228_demo_01.log
```

命令输出一行 JSON。**它只建目录和日志，不会开始下载，也不会自动把其他程序的输出写入日志。** 在下载器界面将保存目录设为 `directory`，日志文件设为 `log` 并选择追加。没有日志选项的工具，按下文写一条简短的人工记录。

### 方式二：在自己的 Python 下载脚本里取路径

```python
from pathlib import Path
from tme_lab import Lab
lab = Lab(config='configs/paths.local.yaml')
paths = lab.data.prepare_download('20261228_demo_01')
destination = Path(paths['directory'])
log = Path(paths['log'])
print(destination, log)
```

两种方式选一种即可。不要在两台机器或两个进程里同时向同一文件写入。批次名相同会复用文件夹和日志，不会替你锁住下载任务。

### 一个可选的 Bash 模板

下面只适用于**已获准的公开 HTTPS 文件**。先提供 `URL`、`BATCH` 和 `CFG`；将 `asset.bin` 换成实际目标文件名。经过身份认证的下载用原有受控工具，别把令牌和签名链接写进命令历史或日志。本例只记录时间、批次与退出码，不把敏感响应写入日志。

```bash
(
  set -eu
  : "${URL:?请先设置公开来源 URL}" "${CFG:?请指定配置}" "${BATCH:?请指定批次}"
  pair=$(python3 -B -m tme_lab --config "$CFG" prepare-download "$BATCH")
  dest=$(python3 -c 'import sys,json;print(json.load(sys.stdin)["directory"])' <<<"$pair")
  log=$(python3 -c 'import sys,json;print(json.load(sys.stdin)["log"])' <<<"$pair")
  printf '%s batch=%s file=asset.bin start\n' "$(date -Is)" "$BATCH" >>"$log"
  rc=0
  curl -q --proto '=https' -fL -C - -o "$dest/asset.bin.part" -- "$URL" || rc=$?
  printf '%s batch=%s file=asset.bin exit=%s\n' "$(date -Is)" "$BATCH" "$rc" >>"$log"
  exit "$rc"
)
```

该模板把文件保留为 `.part`，避免误当正式原件。仅在来源版本和断点身份一致时续传。完成第 06 节核验后再人工确认最终文件名，避免覆盖已存在的同名文件。

## 06 下载中断和完整性检查

### 接班时先看现场，不要直接重跑

1. 确认批次与当前来源版本一样，核对日志最后一条记录、下载器状态和文件大小是否仍在变化。若还有写入者，联系原负责人，不要开第二个任务。
2. 原下载器支持续传时，使用同批次、同一文件、同一工具的续传选项。重新调用 `prepare-download` 只会找回位置，不会恢复网络连接，也不会告诉你哪里断了。
3. 若来源换版、校验不符或不支持续传，保留旧失败记录，另开批次或新目标；不要把两个版本拼接。日志里注明旧批次、失败原因和新批次。
4. 退出码非零、只有开始没有结束、文件仍增长、下载工具仍声明未完成，均不能记作已验收。退出码为零也只能说明该工具认为传输完成。

### 文件核验清单

| 检查 | 看什么 | 失败怎么办 |
|---|---|---|
| 范围 | 将来源预期清单和实收清单双向对照，分别列缺件、多件、重复和零字节 | 明确是计划内子集还是意外缺失，不把空文件当阴性 |
| 身份 | 对准发布版、大小和供应方提供的同算法摘要 | 不匹配时停止使用该件；不要把本地生成的摘要当官方证明 |
| 可读性 | 按实际格式检查压缩流、归档目录、表头、矩阵维度和关键字段 | 通过解压不代表字段正确；遇损坏只补对应文件 |
| 空间 | 预留解压、临时输出和正式副本空间 | 不足时停写并协调，不能清理别人的批次腾位置 |

Linux 示例，先把 `FILE` 设为**本批次已停写文件的完整路径**。只运行适合该格式的一条归档检查。工具不在当前环境时用已批准的等效工具。

```bash
stat -c '%s bytes  %n' -- "$FILE"
sha256sum -- "$FILE"
```

- gzip：`gzip -t -- "$FILE"`；ZIP：`unzip -t "$FILE"`；tar.gz 可另用 `tar -tzf "$FILE"` 检查成员列表。对超大文件先评估读盘成本；不要直接解到正式区。
- 没有官方摘要时，写明“仅本地 SHA-256，官方未提供”。需要核实文件类型时检查实际内容，不以扩展名代替验证。
- 核验通过后，记下实收范围、完整性依据、异常和最终文件名。保留原始字节与来源关系，下一步只在独立工作位置解析。

## 07 把原件整理成可用的数据

> 本节是人工工作规范，不是自动转换命令。原件只读；解析输出先放在自己获准的工作位置。可复用的解析逻辑维护在 Home 的 `data_pipeline/`，不要散落在不同下载批次里。

### 先回答每行到底是什么

记录一行代表患者、样本、切片、视野、细胞、细胞核、spot、bin、区域还是分子。一个研究的多个发布可能覆盖同一批材料，不能直接相加当成新患者。不同视野的本地编号会重复，不能仅用行号或条码作全局主键。

```text
研究 study_demo，来源版本 r1，批次 demo_001
样本 S01 → 切片 A → 视野 F1 → 本地细胞 7 → 值 0，实测
样本 S01 → 切片 A → 视野 F2 → 本地细胞 7 → 值空，未测
```

这里是两条不同细胞观测、一个样本。保留两条原始记录和各自的键，不能按 `7` 合并，也不能把未测改成零。若分割算法改变，要另记实例版本。上例没有提供患者证据，不能由样本编号推断患者数。

### 解析时留下哪些信息

| 项目 | 最低限度要留下的内容 |
|---|---|
| 来源 | 公开来源号、发布版、批次、原件相对位置、原件指纹、使用范围 |
| 处理 | 解析程序所在提交、参数、参考版本、软件环境、处理日期、排除原因 |
| 实例 | 研究、测量、样本、场景或视野、本地键及版本。缺哪一级就注明未知 |
| 特征 | 物种、稳定特征 ID、面板、原列名、层名和量纲。RNA 与蛋白不能按同名直接拼列 |
| 空间 | 坐标轴方向、原点、尺度、单位、坐标系、分割与配准证据。不知道就保留未知 |
| 缺失 | 实测零、未测、未取材、失败、质控排除分别保存。人为遮挡与测量失败分开 |

### 写库前的三个反例

- 将坐标表打乱顺序，再按键合并：结果应相同；缺键、重键或多出的键要列明，不能默默按行拼接。
- 只有像素坐标时，不应得到微米距离。两个未配准视野不得跨视野连边；相邻切片不自动视作相同细胞。
- 若某一步需要从数据学习均值、阈值或特征集合，保留未拟合版本供后续分折。不能把全队列拟合的结果当成无泄漏的测试输入。

## 08 写入自己的数据库并回读

### 只做资料整理的人，完成这里就可以交接

数据库的表名、地址、写入程序和访问权限由你或课题负责人管理。TME_Lab 不要求改现有数据库，也没有 `import-db` 或自动入库服务。下面是最低交接约定，不是要求额外建四张新表。

| 记录类型 | 建议能查回的内容 | 示例 |
|---|---|---|
| 批次 | 本批来源、实收范围、摘要、日志位置 | `demo_001` 对应来源 `study_demo@r1` |
| 原始材料 | 原始键、测量粒度、文件指纹和使用边界 | `S01 / A / F1 / 7` |
| 派生结果 | 产品版本、解析程序版本、参数、单位、缺失原因 | `expr_r1`，计数，未测保留空值 |
| 写入记录 | 目标库与表的受控标识、逻辑版本、写入量、失败量、回读结论 | 写入 2 行，读回 2 行，缺失 1 行 |

### 推荐的写入次序

1. **预览**：先把一小批写入测试库、临时表或独立版本。列明应写多少行、主键是什么、冲突时是拒绝还是按版本保留。不得默认覆盖同名正式表。
2. **核对**：比较原件、解析结果和待写入记录，检查单位、空值、重复键和过滤行。记录“输入行数 = 保留行数 + 排除行数”的适用条件；做聚合或拆表时另列映射关系。
3. **写入**：用你现有的事务或版本发布方式执行。相同批次重试先查上次是否已提交，不能盲目追加；内容或规则改变就分配新版本。若部分写入，先暂停下游使用。
4. **回读**：另开一个只读连接，按批次和版本查实际记录，不要只看写入程序的成功提示。对比行数、唯一键、各类缺失计数和几个固定值；再核对来源与产品的对应关系。
5. **交接**：记录负责人、回读结果、未解决异常与旧版恢复位置。要让 SDK 能查询新研究，还需管理员独立发布目录；只做个人库时无需执行这一步。

### 回读示例与停止条件

沿用第 07 节：应读回两条观测、两个不同复合键、一个实测零和一个未测值。如果只有一行，先查是否误用了本地细胞号作为主键；若有两个零，先查清洗或数据库默认值。**任何一项不符，不宣布入库完成。**

如果你使用关系数据库，可按实际表名、列名及驱动参数规则改写下面的只读示例。假设 `obs_key` 已包含完整复合身份，`value` 允许空值，示例仅含「已测」和「未测」两种状态。绑定 `batch=demo_001`、`product=expr_r1`，预期依次为 `2, 2, 1, 1`。这不是平台内置表，也不要求换数据库。

```sql
SELECT COUNT(*), COUNT(DISTINCT obs_key),
       SUM(CASE WHEN value = 0 THEN 1 ELSE 0 END),
       SUM(CASE WHEN value IS NULL THEN 1 ELSE 0 END)
FROM observations
WHERE batch_id = :batch AND product_id = :product;
```

缓冲区不自动清理。确认没有写入者、可恢复的原件已保留、入库回读完成、下游无直接引用且满足留存要求后，由负责人另行决定清理范围。只有记录或软链接、没有可恢复原件时不能清理。

## 09 检索研究并固定版本

### 在自己的脚本里只查目录

以下代码使用默认配置或环境变量（第 04 节）。配置不在默认位置时，给 `Lab` 传入 `config` 路径。查目录不需要权重、运行目录或任务。只看条目数，执行到第一条 `print` 就够了；查详情再用同一次查询的标识和版本。

```python
from tme_lab import Lab

lab = Lab()
result = lab.data.search(scope="breast")
print(result["version"], result["count"])
if result["datasets"]:
    first = result["datasets"][0]
    card = lab.data.describe(first["dataset_id"], version=result["version"])
    print(card["dataset_id"], card["title"])
```

### 先查目录，再确认是不是同一项研究

下面的查询不读取矩阵、患者清单或真值。使用管理员提供的配置；如换了终端，先按第 04 节设置变量。`breast_atlas_wu` 是示例标识，不存在时以实际检索结果替换。

```bash
python3 -B -m tme_lab --config "$CFG" list --scope breast
python3 -B -m tme_lab --config "$CFG" search --platform Xenium
```

命令成功时返回 JSON，`count` 是研究或资源条目数，不是患者数。`datasets` 是研究卡片列表。空列表可能只是条件不匹配；命令报错不能当成空列表。

```bash
VERSION=$(python3 -B -m tme_lab --config "$CFG" list | \
  python3 -c 'import json,sys; print(json.load(sys.stdin)["version"])')
python3 -B -m tme_lab --config "$CFG" show breast_atlas_wu --version "$VERSION"
```

把返回的 `version` 记在工作记录中。后续查询同一批实验时使用**记录下来的值**，不要每次动态获取最新版本。若切换配置，必须核对该配置的版本和权限，不混用候选与日常配置。

### 两种查询有何区别

| 功能 | 如何使用 | 怎样解释结果 |
|---|---|---|
| 原有目录 | `list` 与 `show` | 原 ID 和固定字段；`--scope` 按主分类精确过滤，`--search` 的空格分词需全部命中 |
| 扩展目录 | `search` 与 `describe` | 另支持 `--platform` 声明字符串过滤。有固定组织索引时可用规范 ID 查同一张卡 |
| 目录预检 | `layout` | 查看版本、根结构、研究和准入数量。仅检查目录形态与索引，不证明大文件内容完整 |
| 独立候选核验 | `python3 -B tools/check_organization.py --config "$CAT"` | 仅管理员按需运行，检查候选清单、文件和原件链接身份；不是日常检索命令 |

### 数据库和平台目录如何衔接

要把新研究交给平台使用，向数据管理员提交研究 ID、来源登记号、产品清单、处理版本、单位、许可依据和回读证据。管理员在独立位置生成新快照，核对研究、来源、文件三张索引及可信摘要，审核后再启用配置。当前没有通用自动发布命令。不得原地改旧快照或借用他人的批准标志。

同一研究的 `dataset_id` 和 `canonical_id` 不代表两组患者。`products` 是待核验目录引用，不保证文件可读；`scope_review=true` 时先核对主分类与实际位置，不自行合并。研究报告某平台不代表某位患者有该测量。

## 10 按许可读取矩阵和空间坐标

> 只读取管理员提前裁剪并单独批准的小型 H5AD 导出。拿到目录卡、能看见文件路径或获准下载，都不能替代这项许可。只读候选不允许读取研究导出。

### 使用前向管理员取得五项信息

准备指定用途的研究配置与目录版本、原研究 ID、产品 ID、测量和处理层信息、空间与选择键信息。最后两项应写清观测单位、量纲、场景、坐标系、长度单位以及实际的观测键和特征键。不得把研究配置交给模型进程。

### 空间示例：只取两行两列

下段在 Python 会话中运行。先把 `research_config` 和 `fixed_version` 设置成获准值；示例产品、观测和特征 ID 均为虚构，实际应换成管理员确认的键。

```python
from tme_lab import Lab
lab = Lab(config=research_config)
t = lab.data.read_observation(
    'toy', version=fixed_version, product_id='exp01',
    obs_ids=['s3', 's1'], feature_ids=['gene3', 'gene1'],
)
m = t.matrix(assay='rna', unit='spot', layer='counts')
xy = t.coordinates(unit='spot', frame='scan1', length_unit='pixel')
assert m.shape == (2, 2)
assert [row[0] for row in xy] == list(m.obs_ids)
print(m.shape, m.source.product_id, t.length_unit)
```

非空间产品直接返回 `MatrixView`，直接访问 `.shape`、`.obs_ids`、`.feature_ids`、`.values` 和 `.source`，不要再调用 `.coordinates()`。空间产品返回 `TissueView`，只对应一个场景、一个观测单位和明确的测量层。代码不会凭名称猜层，也不自动做空间配准或物理单位换算。

**例：同一份坐标，试两种邻域。** 保留上例的观测键和像素坐标，在自己的脚本里分别按最近的若干个点、固定像素半径选邻居，记录参数并比较结果。无需修改读取器，也不用给所有数据增加邻接矩阵字段。上例只有两个点，用于验证对齐；实际比较要另选有足够观测的获准区域。研究许可不等于训练许可。

### 读到结果后检查什么

- 按请求顺序对齐观测和特征；实测零是 `0`，未测是 `None`。未知尺度不能按微米报告。不要把坐标中心当细胞轮廓。
- 一个导出文件最多 64 MiB，每轴最多 250,000 个键，选区最多 1,000,000 个数值。先完整核验文件字节再取子矩阵，所以缩小选区不能解决文件本身超限。大文件请管理员另行分块。
- 如需复现，保存 `.source` 中的数据集、版本、产品和文件摘要，另记所选特征、层、坐标系与顺序。不要把研究数据打印到公共日志。导出格式及双重摘要见[研究导出说明](observation-exports.md)。

没有真实许可也可在仓根运行 `python3 -B -m unittest discover -s tests -p 'test_h5ad.py' -v`。合成测试覆盖乱序选取、稠密与稀疏矩阵、掩码和拒绝路径。看到跳过时请核对科学依赖，不能将跳过当作已验证。

## 11 接入方法并预览实验

### 先确认任务版本

使用第 04 节配置的 `benchmark_root`。`python3 -B -m tme_lab tasks` 列出现有预测协议；`python3 -B -m tme_lab tasks early_localization_v1` 查看单项。检查评价单位、指标、缺失字段及协议摘要。查询只读协议，不授予数据访问权。详见[任务协议说明](../benchmarks/README.md)。无本机配置时可直接使用下面的离线预览。

### 四种改动，四个不同位置

| 要改变的内容 | 维护位置 | 交接时说明什么 |
|---|---|---|
| 如何计算一个生物学表型 | `biology/` | 分子、分母、单位、不可测条件；实测与预测使用相同定义 |
| 可用字段、终点、评价单位、划分、失败方式 | `benchmarks/` | 协议 ID、版本及变更范围；不能用模型配置覆盖 |
| 表示、网络、参数、训练或推理实现 | `methods/<method_id>/` | 入口、环境、适用输入和输出；第三方原件另按 `third_party/` 追溯 |
| 同一方法比较哪些特征、种子和变体 | `experiments/` | 固定任务、共同对照、变体差异与预算 |

一次性探索可以留在自己的脚本里，不必为每个想法登记方法。要作为独立方法长期维护时，实现放 `src/`，命令入口放 `scripts/`，结构与消融放 `configs/`，单元测试放 `tests/`。在 `methods/registry.yaml` 登记状态。没有可用入口时保持 `null`，不能把已登记写成已复现。普通参数调整不复制新工程；基线是实验角色。

### 可直接执行：离线看清三组实验的差异

在仓根先执行 `python3 -B -m tme_lab overview`，从 `experiments` 取实验 ID，再执行 `python3 -B -m tme_lab preview fig4_extra_spatial_value --fold 02 --stage test`。请核对每个变体的字段、缺项与 `preview_sha256`。这个命令使用当前仓库定义，不读本机配置。下面保留显式传入三个定义的 Python 用法。

```bash
python3 -B - <<'PY'
from pathlib import Path
from tme_lab import Lab
from data_pipeline.local import mapping, read
def spec(name):
    return mapping(read(Path(name).absolute()))
plan = Lab().tasks.preview(
    spec('experiments/paper/fig4/extra_spatial_value.yaml'),
    spec('benchmarks/forecasting/early_localization_v1.yaml'),
    spec('methods/registry.yaml')['methods'], fold='02', stage='test')
print(plan['preview_only'], plan['task_status'], plan['plan_status'])
for item in plan['entries']:
    print(item['variant'], len(item['features']), item['features'][-1])
PY
```

当前示例预期打印 `True pending pending`。基础组 6 个字段，最后是 J0；增量组 7 个，最后是 H0；置换组 7 个，最后是 H0_permuted。J0 是基线功能定位，H0 是界面覆盖。三组不能获得同一份特征并集。还要验证置换改变了 H0 而没有改变共同基线。

`preview_id` 只标识预览。它不会创建运行、划分患者或发放权限。现有 v1 任务包无法仅凭同一方法 ID 区分三组；当前示例应停在预览，不能拿它直接开训。

## 12 获取任务输入和权重

> 这是已批准任务的操作模板，不是获取权限的途径。先取得任务负责人给出的固定清单。没有清单时，改用第 02、03、11 节练习。

### 开始前对照这张表

| 变量 | 来自哪里 | 容易混淆的地方 |
|---|---|---|
| `TASK_CFG` | 可信操作员给调度侧的配置文件 | 不用研究配置代替，不发给外部模型 |
| `DATASET`、`VERSION` | 固定的原研究 ID、目录版本 | 别名只能帮你查研究，不能当许可键 |
| `TASK`、`METHOD` | 已批准的任务和登记的方法 ID | 不是任意目录名，也不是预览 ID |
| `WEIGHT`、`WEIGHT_VERSION` | 方法要求的权重 ID 及其独立版本 | 权重版本不等于目录版本；无需权重的方法省略 |
| `RUN`、`PREDICTIONS` | 新提交 ID、已核对的预测 JSON 的绝对路径 | `RUN` 是一个名称，不是路径；不要提前建同名目录 |

### 获准后，先检查输入，不向终端输出逐例信息

下例适用于 Bash，让命令失败时整个管道也失败。只在受控机器运行；最终仅打印数量和摘要。正式调用时使用同一固定版本，禁止在提交前换成“最新”。

```bash
(
  set -eo pipefail
  python3 -B -m tme_lab --config "$TASK_CFG" inputs "$DATASET" \
    --version "$VERSION" --task "$TASK" --method "$METHOD" | \
    python3 -c 'import json,sys; v=json.load(sys.stdin); print(len(v["rows"]),v["view_sha256"])'
)
```

`inputs` 返回患者级、治疗前、单标量任务的许可输入。每行只含化名 `patient`、`fold` 和 `features`。必须满足研究已核验且允许训练、任务协议已批准、视图已登记、摘要和允许字段完全匹配。输入包不是训练标签或通用组织张量。

```bash
python3 -B -m tme_lab --config "$TASK_CFG" weight "$WEIGHT" --version "$WEIGHT_VERSION"
```

`weight` 只核验指定 `weights.safetensors` 的 SHA-256 并返回本机位置，**不下载、不反序列化、不构建模型**。不得转发输出中的私有路径。使用前还需核对结构、特征顺序、预处理、训练暴露范围及适用折。每折拟合的特征变换不能写回全队列公共产品。

### 材料齐了以后，怎么启动方法

查方法登记表中的 `entrypoint`、状态及方法文档，在该方法独立环境按其说明运行，而不是猜一条 `train` 命令。入口为 `null`、任务为 `pending` 或任一许可缺失，均停在准备阶段。运行时只提供许可输入和本次工作位置，记录实际命令、版本、折、种子和验证选模依据。检查点留在对应训练运行；拟复用的参数另行审核、登记，不能看到测试成绩后再挑权重。

## 13 提交预测并留存回执

### 先准备预测文件，再提交一次

v1 输入是多少个患者，就必须提交多少行。患者键和外折必须与输入一致；每个患者恰好出现一次。成功行给有限数值、`reason` 为 `null`；失败行给 `null` 和简短的非敏感原因。不能删掉难例、额外附加标签列或自己填写成绩。

下面是**结构模板**。三个尖括号占位值都必须替换成真实的 64 位小写十六进制摘要；示例患者键和折也不能照抄。`code_sha256` 是实际代码归档的摘要，不是 Git 短提交号。

```json
{
  "view_sha256": "<输入包回执中的原始字节摘要>",
  "code_sha256": "<实际代码归档的摘要>",
  "config_sha256": "<实际生效配置的摘要>",
  "rows": [
    {"patient":"p1", "fold":"a", "value":0.30, "reason":null},
    {"patient":"p2", "fold":"b", "value":null, "reason":"missing_measurement"}
  ]
}
```

### 写操作：仅在批准且确认没有既有回执时执行

```bash
python3 -B -m tme_lab --config "$TASK_CFG" submit "$DATASET" \
  --version "$VERSION" --task "$TASK" --method "$METHOD" \
  --run-id "$RUN" --predictions "$PREDICTIONS"
```

| 现象 | 应当怎么做 |
|---|---|
| 返回 `run_id`、`rows`、`failures`、`sha256`、`scored=false` | 核对行数和失败数；把原始回执交给独立保存方。提交落在 `run_root/<run_id>/submission.json` |
| 终端断开、未收到回执 | 先按 ID 查提交是否存在、是否完整，对照原始字节与日志。未查清前不要提交第二次 |
| 提示 `run ID already reserved` | 可能已成功，也可能写入中断。保留目录交由负责人检查，禁止删除后重试 |

现有提交命令会自行创建目录。不要把训练日志或检查点提前放到同一个 ID 下。若需要重试，经确认后用新 ID 并注明上次尝试。`scored=false` 仅说明提交已经保存，绝不是零分或评分成功。

**只想练一次、不写真实运行目录？** 在仓根执行 `python3 -B -m unittest discover -s tests -p 'test_local_api.py' -v`。查看 `test_cli_round_trip`、`test_prediction_receipt_and_duplicate` 和 `test_cannot_drop_failures_or_inject_labels`，分别演示正常提交、拒绝覆盖和拒绝漏报。字段约定见[本机接口](local-api.md)。

## 14 独立评价分析和作图

### 交接顺序

```text
方法端：独立预测 + 提交回执
                   ↓
评价端：冻结名册 + 留出真值 + 规则 → 核对提交 → 受控逐例损失
                   ↓
分析端：同一人群上的配对差值与不确定性 → 已批准汇总表
                   ↓
制图端：图、来源表标识、运行 ID、显示参数 → 可发布说明
```

**评价端已实现的范围**：`score` 与 `replay` 只接收显式、独立的评价配置。先核验整批提交，再按 `require_complete` 规则计算 v1 患者级 MAE。支持 JSON 和 TSV 汇总，拒绝用成功子集替代全量名册。参见[评价端契约与合成验证](../evaluation/README.md)。普通目录、方法视图或回执均不单独授权计分。

本版不自动训练、不自动做推断统计或制图。`history/BC_model/` 的旧评测只适用于原协议和原输入，不向冻结实验追加新提交。

### 评价人先做四项核对

1. 在看结果前固定准入人群、目标时间窗、患者分组、输入预算、主指标、失败规则和可评条件。划分不清或真值缺证据时停止计分。
2. 核对回执、实际提交字节与冻结名册。分别汇报未准入、目标不可测、方法失败和成功人数。无可评者不报零分；不能只挑成功患者重算分母。
3. 同一测量定义用于实测和预测组织。没有配准时不做逐细胞配对；有多次抽样时先逐次读出，再按预定方案汇总到患者。
4. 逐例表留在独立环境。分析和制图只接收各自获准的最小信息，公开文档只放许可范围内的汇总。

### 算一个例子，避免把方向读反

假设某位患者的早期定位指标 J1 为 0.40，基础组预测 0.20，增加空间信息组预测 0.30。两组绝对误差为 0.20 和 0.10。若协议定义“基础误差减增量误差”，配对差值为 **+0.10**，表示这个例子误差降低。它不是群体结论；预定区间含零时不确认优势。预测改善也不证明因果。

### 画完图要能反向查账

从图号能找到汇总表版本、运行 ID、任务和划分、方法配置、输入版本、源代码与许可权重。图注写单位、分母、失败处理、实测或预测、误差线含义。重新配色可以重画，不应因此重训或重新选择病例。可发布的说明放 `docs/results/`；原始输出、患者表和日志不入 Git。

## 15 协作版本和交接模板

### 什么时候值得把代码变成公共接口

**先在脚本里验证。** 新格式先写小段转换代码，新算法先用自己的数据结构。保留能复现的输入版本、参数和结果；不为猜测中的需求预留一批必填字段。

**遇到重复需求再提取。** 例如，几个分析都需要按观测键对齐坐标，就复用第 10 节的按键读取；如何建图仍留给各自的方法。只有当多个使用者需要同一种操作，且能说清单位、缺失值和失败条件时，才把共同部分提成小函数或可选适配器。

**已有调用者时保护旧结果。** 给新能力补最小例子和测试，用旧例子检查原行为。改变字段含义、单位或权限时，另定版本并说明迁移方法，不静默改旧接口。正式比较前固定本次输入、划分和评分规则，不把这次实验的选择强加给下个课题。

### 如何改代码而不破坏别人手上的工作

在自己的工作副本开发。先记录 `git status -sb` 和 `git log -1 --format='%H %s'`，核对以哪个提交为基础、哪些文件是别人未提交的。Git 分支是代码历史，不是数据快照。服务器上有提交不代表其他机器或 GitHub 已收到它。

1. 普通迭代沿用方法和模块目录；新变体用配置追踪。只改文档时检查命令与引用；修改公共接口时先测相关模块，再执行第 02 节回归。
2. 逐文件查看 `git diff`，未跟踪文件单独打开核对。仅暂存你负责的文件，提交前检查 `git diff --cached --stat` 和 `git diff --cached --check`。避免整仓暂存。
3. 机器配置、源数据、权重、下载日志、受控图片、逐患者结果与原作者源码不随仓库发布。需要推送、数据切换、回退或清理时，先明确授权与备份，再单独执行。

### 可直接复制的交接单

```text
日期 / 交接人 / 接手人：
仓库分支 / 提交 / 未提交修改：
解释器 / 依赖版本 / 配置用途（不贴配置内容）：
来源与版本 / 使用边界 / 研究 ID / 批次：
缓冲目录 / 日志位置 / 是否仍在写入：
预期、实收、通过、失败、缺件数 / 核验依据：
解析程序与参数 / 单位 / 缺失规则 / 已知局限：
库内对象及版本 / 写入数 / 回读数 / 唯一键检查：
如涉及实验：目录版本 / 协议 / 划分 / 方法 / 权重 / 运行 ID：
回执、报告或图表位置 / 是否正式计分：
已完成 / 失败 / 跳过 / 未验证：
下一步从哪里继续 / 谁负责 / 何时必须停下：
```

### 一个合格的交接例子

“`demo_001` 计划接收 3 件，2 件已按提供方摘要核对，第 3 件中断；原下载器已退出，断点和追加日志保留。前 2 件仅完成解析预览，未写正式库。下一位先核对第 3 件的来源版本，再用原批次续传；若版本改变，另建批次。”

接班人读到这段话就知道不能重下整批、不能删断点，也不能把预览当作已经入库。对外分享时只留脱敏标识，私有路径在受控环境内部交接。

## 16 常见问题和命令速查

### 当前 CLI 子命令

仓内 `overview`、`check`、`preview` 使用 `python3 -B -m tme_lab 子命令 参数`，不接收 `--config`。其余命令按第 04 节选配置：`python3 -B -m tme_lab --config "$CFG" 子命令 参数`。用 `子命令 --help` 查看参数；正常返回 JSON，报错先看退出码和标准错误。[平台工作台](../PLATFORM.md)给出复核示例和结论边界。

| CLI | Python 对应入口 | 作用及写入范围 |
|---|---|---|
| `overview` | `lab.overview()` | 只读；查看仓内协议、方法、实验、缺项和阻塞原因 |
| `check` | `lab.check()` | 只读；检查仓内关联、静态导入与首页链接 |
| `preview` | `lab.tasks.preview_experiment()` | 只读；按实验 ID、折和阶段预览，不启动运行 |
| `layout` | `lab.data.status()` | 只读；检查根结构和目录计数，不是全面审计 |
| `list` | `lab.list()` | 只读；按主分类、关键词列研究 |
| `show` | `lab.show()` | 只读；按原 ID 和固定版本查详情 |
| `search` | `lab.data.search()` | 只读；平台声明、关键词和可选别名检索 |
| `describe` | `lab.data.describe()` | 只读；原 ID 或已登记规范 ID |
| `prepare-download` | `lab.data.prepare_download()` | **写入**；准备下载目录和可追加日志，不传输文件 |
| `tasks [任务ID]` | `lab.tasks.list()` / `lab.tasks.describe()` | 只读；查询预测协议、状态、摘要和缺失项 |
| `inputs` | `lab.tasks.inputs()` | 只读；返回许可任务包，不是完整研究资料 |
| `weight` | `lab.weights.resolve()` | 只读；核验并定位登记权重，不加载模型 |
| `submit` | `lab.runs.submit()` | **写入**；独占新运行 ID 并封存一次提交，不计分 |
| `verify-run` | `lab.runs.verify()` | 只读；核对独立回执和当前许可输入的名册与版本，不计分 |
| `check-batch` | `lab.evaluation.check_batch()` | 评价端；整批查验至真值边界，不开答案、不计分 |
| `score` | `lab.evaluation.score()` | 评价端；只读整批核对后计分，按原计划顺序返回 JSON 或 TSV 汇总 |
| `replay` | `lab.evaluation.replay()` | 评价端；独立保留报告摘要后重新计分比对，不加载模型 |

Python 另有 `lab.data.read_observation()` 与 `lab.tasks.preview()`，分别见第 10、11 节。`inputs`、`weight`、`submit` 也有原有的 `lab.inputs()`、`lab.weight()`、`lab.submit()` 写法，检查规则相同。

### 出错时先分清哪一层有问题

| 现象 | 先做什么 |
|---|---|
| 没有模块或子命令 | 查解释器、`tme_lab.__file__`、分支与提交，确认没有误用旧安装 |
| 找不到配置、根不合法或无权限 | 用显式绝对配置路径；请管理员核对真实目录、挂载和账户。不要自行扩大权限 |
| `discovery-only release` | 当前是只读候选。下载换获准的日常配置，研究读取另申请许可 |
| `root_layout_ok=false` | 根结构与预期不符，交管理员核对。不要移动未知目录来消除提示 |
| `digest mismatch`、`version mismatch` | 先停止使用；核对固定版本和可信原始摘要，不把当前文件的摘要直接填回配置 |
| `no ... grant`、`not approved`、`pending` | 尚未获得对应许可或协议未定；保留错误和标识，不修改真实批准字段 |
| 观测选择、层名、单位或尺度错误 | 查产品清单和实际测量；不回退到别的层、不补零、不猜微米 |
| `run ID already reserved` | 按第 13 节查回执和部分写入；不覆盖，未查清前不重复提交 |

仍不能解决时交付第 15 节的交接单，另附脱敏后的完整错误、退出码和最小复现命令。不要附患者表、令牌、密钥或带授权参数的链接。
