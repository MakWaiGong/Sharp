"""Build the publication/OOF/gap matrix from signed-off *aggregates* only.

The CSV is the interchange format. XLSX rendering is optional; no ML or patient
files are required. The release is deliberately pinned, not a mutable leaderboard.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT/'docs/benchmark_data'
RECEIPT = '8885aa341488e703916601faecf03ca96e520ea6a2c99e5c035887f24a4555e2'
HISTORY = '0a60568f616e54c559fe435279963012693cc28bb58adf9e1dd1a348cfc5d477'
PLAN = '41e6bb3d4a800aaf77063685dd7e0f42d580c92d867457687657ee51d0e9e39a'
CONFIG = '009b758a4b0c8e3c36a3886d4db397f634d19e03af361a3909b088f5c9ef9014'
ECO = '微环境空间生态状态表征'
MAIN = '治疗条件下的微环境重塑预测'
RESP = '重塑辅助的临床响应预测'
MAIN_GROUP = 'TONIC｜核心区 CD8 T 密度'
TRACKS = {
    'stanford_annotation': ('Stanford｜注释复现', '患者宏 F1 ↑', 'stanford'),
    'stanford_neighborhood': ('Stanford｜邻域构成', '组成 JSD ↓', 'stanford'),
    'tonic_panel': ('TONIC｜蛋白均值', '标准化 MAE ↓', 'tonic'),
    'gse_static': ('GSE246613｜非空间', '对数损失 ↓', 'gse'),
}
METHODS = {
    'markers_linear': ('标记物逻辑回归', '35 个标记；无坐标。预设注释参照。'),
    'field_mean_linear': ('标记＋视野均值', '同一完整视野的标记均值，不用邻接。'),
    'shuffled_hops_linear': ('标记＋置换邻域', '视野内置换位置后重建图，特征与真实图同维。'),
    'cellcharter_hops_linear': ('标记＋真实邻域', 'CellCharter 一、二跳均值核＋线性探针；非完整聚类。'),
    'markers_catboost': ('标记物 CatBoost', '同一组 35 个标记，不加坐标。固定浅树。'),
    'marker_ablation_linear': ('去谱系标记探针', '移除预设的 15 个标记，只作敏感性分析。'),
    'field_pool': ('视野其余细胞', '使用标记探针的折外预测；排除中心细胞。'),
    'shuffled_neighbors': ('置换位置的近邻', '同一批预测类型，按视野内打乱后的 8 近邻计数。'),
    'actual_neighbors': ('真实位置的近邻', '按真实 8 近邻汇总预测类型；直接利用已知几何。'),
    'no_change': ('原值不变', '历史参照。基线蛋白均值延续，不是区域密度。'),
    'train_mean_delta': ('基线＋平均变化', '训练折内平均变化；与旧结果核对。'),
    'ridge_delta': ('岭回归预测变化', '仅重算历史折外预测的误差，不重新训练。'),
    'train_mean_followup': ('随访均值', '各训练折、各通道独立计算随访均值。'),
    'train_median_followup': ('随访中位数', '训练折内绝对损失的最优常数；不使用个体基线。'),
    'train_median_delta': ('基线＋变化中位数', '逐通道求训练患者配对差的中位数。'),
    'train_prevalence': ('训练折阳性率', '各折只用训练侧阳性率；折间常数不同。'),
    'rna_logistic': ('细胞等权逻辑回归', '基线 54 个基因，先按患者对细胞等权平均。'),
    'rna_catboost': ('细胞等权 CatBoost', '同一患者均值向量；不选阈值。'),
    'bag_equal_logistic': ('输入包等权逻辑回归', '各包内取细胞均值，再在患者内对输入包等权。'),
}
OLD = {'no_change', 'train_mean_delta', 'ridge_delta'}
COLUMNS = ['task','group','method','metric','score','evidence','scope','protocol','method_id','reference',
           'improvement','median','lower95','upper95','wins','ties','losses','n_patients','n_failed',
           'fold_scores','pooled_macro_f1','brier','auroc','ap','sensitivity_at_05','specificity_at_05',
           'source','sha256','note']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pinned(path, expected):
    if digest(path) != expected:
        raise ValueError('Changed release file: '+path.name)
    return json.loads(path.read_bytes())


def public_rows(doc):
    spora = 'https://arxiv.org/html/2610.24002'
    centi = 'https://zenodo.org/records/25217313'
    niche = 'https://figshare.com/articles/software/NicheFlow_-_Data_Checkpoints_and_Results/30426610'
    wang = 'https://europepmc.org/article/PMC/PMC10533410'
    greenwald = 'https://doi.org/10.1038/s43018-026-01114-5'
    def row(task, group, scope, method, metric, score, evidence, note, source):
        return dict(task=task, group=group, scope=scope, method=method, metric=metric, score=score,
                    evidence=evidence, note=note, source=source, protocol='published_native')
    for method, score, note in [('VirTues sp32', .611, '预训练含该队列；原文区间 0.607–0.615。'),
                                ('KRONOS', .355, '原表未列为预训练暴露；原文区间 0.352–0.358。')]:
        yield row(ECO,'spora｜线性探针','Danenberg 乳腺队列',method,'宏 F1 ↑',score,'原文表 1',note,spora)
    for field, group, scope, evidence, note in [
        ('danenberg2022breast','CentiGraph｜附加探针','Danenberg 子集 · 5 折','作者结果表','142 个患者标识，45,725 细胞；不是 Stanford。'),
        ('nine_cohort_equal_mean','CentiGraph｜九队列','9 个队列等权','作者表复算','含上项；不是患者汇总，不重复计为新样本。')]:
        for name, label in [('measured markers','实测标记'),('KRONOS (corrected wrapper)','KRONOS 修正接口'),('CentiGraph','CentiGraph')]:
            yield row(ECO,group,scope,label,'宏 F1 ↑',doc['published_probe_macro_f1'][name][field],evidence,note,centi)
    for field, label, note in [('test/x/mae','表达 MAE ↓','表达误差，不是核心区密度。'),
                               ('test/nn_class/f1','类型 F1 ↑','使用原生类型分类器评估。'),
                               ('test/spd/mean','空间 SPD ↓','真值到最近生成点的均方距离；不是配准误差。')]:
        for name, record in doc['published_med_glvfm_five_run_mean'].items():
            yield row(MAIN,'MED｜小鼠胚胎发育','GLVFM · 5 次运行等权',name,label,record[field],'作者表复算',note,niche)
    for phase, auc, note in [('仅基线', .77, '基线参照；不能直接迁移到其他来源或终点。'),
                             ('仅早期治疗中', .77, '已使用真实早期活检，信息预算不同。'),
                             ('基线＋早期治疗中', .82, '包含真实随访；不是预测随访表型。')]:
        yield row(RESP,'NeoTRIP｜免疫治疗臂','pCR · '+phase,'正则逻辑回归','平均 AUC ↑',auc,'原文图 6',
                  '75/25 随机留出 100 次。'+note,wang)
    yield row(RESP,'TONIC｜转移性 TNBC','响应 · 治疗中组织','多变量组织特征','AUC ↑',.90,'论文摘要',
              '摘要中最高值，使用治疗中组织。全文未取得；不是基线预测。',greenwald)


def gaps():
    def gap(task, group, method, metric, state, condition, note):
        return dict(task=task, group=group, method=method, metric=metric, score=None, evidence=state,
                    scope=condition, note=note, protocol='not_evaluated', source='TNBC_BENCHMARK.md')
    for method, role in [('原值不变','延续性参照'),('训练折随访均值','常数参照'),('基线＋平均变化','平均迁移参照'),
                        ('训练折随访中位数','绝对损失强常数'),('基线＋变化中位数','稳健变化参照'),
                        ('全组织岭回归','总体丰度＋既定计划'),('核心区岭回归','主要参照；增加基线核心密度'),
                        ('加边缘区岭回归','唯一主要对比；只再加基线边缘密度'),
                        ('核心区 CatBoost','非线性参照'),('加边缘区 CatBoost','同预算非线性增量')]:
        yield gap(MAIN, MAIN_GROUP, method, '原单位 MAE ↓', '仅合成验证', role,
                  '需授权、既定方案、器官与标本、时窗、有效面积与重复性规则；不能用 38 通道成绩填空。')
    for args in [
        (MAIN,MAIN_GROUP,'离线 TabPFN 双输入','原单位 MAE ↓','待权重','同上且回归权重和许可已核','锁定版本、禁用遥测；不上传患者。'),
        (MAIN,'TONIC｜架构扩展','SpaceCat 兼容统计／无图集合','原单位 MAE ↓','待准入','先通过区域主实验测量门槛','核对视野等权与面积加权；同原始输入比较。'),
        (MAIN,'TONIC｜架构扩展','CellCharter／SpaCEy／完整模型','原单位 MAE ↓','待适配','冻结患者读出、同信息和计算预算','先做无图与视野内置换图；不移植图像级折表。'),
        (MAIN,'分布预测','均值迁移／CellOT／分布头','MMD² 或 JSD ↓','待数据','需同尺度单细胞配对分布和权限','蛋白均值不能恢复单细胞分布。'),
        (MAIN,'时空轨迹','NicheFlow／RPCFlow／SPFlow','原生指标','仅原表','安全数据转换、分类器与运行依赖','不能使用留出患者未来坐标；不执行未受信任的序列化对象。'),
        (ECO,'归纳式生态位','CellCharter 聚类／QUICHE','ARI 或 NMI ↑','待真值','独立区域标注、训练侧词典与归纳映射','已测邻域聚合核不能替代完整生态位聚类。'),
        (ECO,'同图像原生评测','VirTues／KRONOS／CentiGraph','宏 F1 ↑','仅原表','原图、分割、权重、许可及预训练暴露','不能用细胞表重绘伪图；spora 是评测工具。'),
        (ECO,'空间转录组分支','GraphST／STAGATE／STAIG','ARI 或 NMI ↑','异平台','同平台独立空间域标签','不将传导式切片重训当新患者泛化。'),
        (RESP,'基线临床响应','阳性率／非空间／静态空间','对数损失 ↓','待终点','同一来源、治疗臂及响应定义','不能用 GSE 的 R/NR 代替 pCR 或 TONIC 获益。'),
        (RESP,'重塑增量','静态＋辅助监督／显式预测表型','配对改善 ↑','待终点','同一响应患者集及合法配对训练监督','内折交叉拟合；留出者无需真实随访。另做置换监督。'),
        (RESP,'NeoTRIP｜独立验证','基线与增强对照','对数损失 ↓','待授权','获取受控数据后按臂核对配对和 pCR','公开的 119 份基线不是 119 个配对。'),
        (RESP,'医院 CosMx','全部新增分析','未定','封存','授权、时相、病灶及独立性另核','仅保留历史汇总，不开病例，不作为新盲测。')]:
        yield gap(*args)


def collect():
    doc = pinned(DATA/'public_v1.json', RECEIPT)
    history = pinned(DATA/'history_v1.json', HISTORY)
    cfg = pinned(PROJECT/'configs/benchmark_public_v1.json', CONFIG)
    plan = pinned(PROJECT/'configs/task_protocol_draft_v2.json', PLAN)
    if (plan['status'] != 'design_only' or cfg['tonic']['eligible_for_main'] or
            digest(PROJECT/'tools/verify_public_benchmarks.py') != doc['verifier_sha256'] or
            digest(PROJECT/'tools/audit_benchmark_assets.py') != doc['aggregate_reader_sha256']):
        raise ValueError('Protocol or verification code changed; issue a new release')
    rows = []
    for r in doc['rows']:
        track, mid = r['track'], r['method']
        group, metric, source = TRACKS[track]
        method, note = METHODS[mid]
        aux = r['aux']
        row = dict(task=r['name'], group=group, method=method, metric=metric, score=r['score'],
                   evidence='历史折外复核' if mid in OLD else '本次补测', scope=f"{r['n']} 人 · {len(r['fold_scores'])} 折",
                   protocol=track, method_id=mid, reference=METHODS[r['reference']][0], n_patients=r['n'], n_failed=0,
                   fold_scores=json.dumps(r['fold_scores']), note=note, source='public_v1/'+source, sha256=doc['reports'][source])
        for k in ('wins','ties','losses','improvement','median'):
            row[k] = r.get(k)
        row['lower95'], row['upper95'] = r.get('interval', [None, None])
        for k in ('pooled_macro_f1','brier','auroc'):
            row[k] = aux.get(k)
        row.update(ap=aux.get('auprc'), sensitivity_at_05=aux.get('sensitivity'), specificity_at_05=aux.get('specificity'))
        rows.append(row)
    for r in history['history']:
        rows.append(dict(task=RESP, group=r['protocol'], method=r['method'], metric='对数损失 ↓', score=r['logloss'],
                         evidence='历史汇总', scope=r['scope'], protocol='legacy_aggregate', brier=r['brier'],
                         auroc=r['auroc'], source=r['source'], sha256=history['source_workbook_sha256'], note=r['limit']))
    rows.extend(public_rows(doc))
    rows.extend(gaps())
    return doc, rows


def export_csv(path, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def render(path, doc, rows):
    import xlsxwriter
    wb = xlsxwriter.Workbook(path, {'strings_to_formulas': False, 'strings_to_urls': False})
    wb.set_properties({'title':'TNBC | 统一评测与 SOTA 成绩矩阵', 'author':'BC_model · Research'})
    navy, teal, blue, rust = '#132F46', '#096C68', '#365D96', '#92531F'
    def style(**kw):
        return wb.add_format({'font_name':'Microsoft YaHei','font_size':10,'valign':'vcenter','text_wrap':True,**kw})
    title = style(bold=True, font_size=16, font_color='#FFFFFF', bg_color=navy, indent=1)
    caption = style(font_color=navy, bg_color='#E8F2F4', indent=1)
    formats = {}
    def cell(kind, shade):
        if (kind,shade) not in formats:
            props = dict(bg_color=['#FFFFFF','#F1F6F8'][shade],font_color=navy,bottom=1,bottom_color='#DDE8EB',indent=1)
            if kind in ('num','int','primary','short','pct'):
                props.update(font_name='Calibri', font_size=11, align='right', text_wrap=False,
                             num_format={'int':'#,##0','short':'0.000','pct':'0.0%'}.get(kind,'0.000000'))
            if kind in ('primary','key'):
                props.update(bold=True,font_color=teal)
            if kind=='link':
                props.update(underline=1,font_color=blue)
            if kind=='gate':
                props.update(font_color=rust,bold=True,bg_color='#FFF2E1',align='center',indent=0)
            formats[kind,shade] = style(**props)
        return formats[kind,shade]
    def sheet(name, heading, sub, heads, widths, data, height=38, freeze=2, accent=teal, kinds=None):
        ws = wb.add_worksheet(name)
        ws.hide_gridlines(2); ws.set_zoom(85); ws.set_tab_color(accent); ws.set_landscape(); ws.set_paper(8)
        ws.set_margins(.30,.30,.42,.44); ws.fit_to_pages(1,1); ws.repeat_rows(0,3)
        ws.set_footer('&LTNBC   /   PUBLIC V1&C仅限科研 · 不含患者明细&R&P  /  &N')
        last = len(heads)-1
        for j, size in enumerate(widths):
            ws.set_column(j,j,size)
        ws.merge_range(0,0,0,last,heading,title); ws.set_row(0,38)
        ws.merge_range(1,0,1,last,sub,caption); ws.set_row(1,38); ws.set_row(2,7)
        fmt = style(bold=True,bg_color=accent,font_color='#FFFFFF',align='center')
        ws.write_row(3,0,heads,fmt); ws.set_row(3,34)
        for i, row in enumerate(data,4):
            if len(row) != len(heads):
                raise ValueError(name+' width')
            ws.set_row(i,height)
            for j, v in enumerate(row):
                kind = (kinds or {}).get(j, 'key' if not j else 'int' if isinstance(v,int) else 'num' if isinstance(v,float) else 'txt')
                if isinstance(v,tuple):
                    ws.write_url(i,j,v[1],cell('link',i%2),v[0])
                else:
                    ws.write(i,j,v,cell(kind,i%2))
        ws.freeze_panes(4,freeze); ws.autofilter(3,0,len(data)+3,last); ws.print_area(0,0,len(data)+3,last)
        return ws
    local = [r for r in rows if r['protocol'] in TRACKS]
    public = [r for r in rows if r['protocol']=='published_native']
    history = [r for r in rows if r['protocol']=='legacy_aggregate']
    missing = [r for r in rows if r['protocol']=='not_evaluated']
    idx = {r['method_id']: r['score'] for r in local}
    def jump(name):
        return (name+' →', "internal:'"+name+"'!A1")
    summary = [
        [MAIN,'核心区 CD8 T 密度','未准入','23 名开发候选；面积共同阳性 17 人，双期核心均有重复视野仅 4 人。','先核实治疗计划、取材、区域单位和重复性；17 人不是合格队列。',jump('区域覆盖')],
        [MAIN,'38 通道蛋白均值','技术参照',f"随访中位数 MAE {idx['train_median_followup']:.4f}，不变 {idx['no_change']:.4f}。改善区间跨零。",'不能借用蛋白均值的分数替代治疗中核心区密度。',jump('开发成绩')],
        [ECO,'七类注释复现','已补测',f"标记探针 F1 {idx['markers_linear']:.4f}，真实邻域 {idx['cellcharter_hops_linear']:.4f}，置换邻域 {idx['shuffled_hops_linear']:.4f}。",'按患者等权，增加邻域未超过标记参照。去掉 15 个标记后明显下降。',jump('配对差值')],
        [ECO,'邻域组成恢复','已补测',f"真实位置 JSD {idx['actual_neighbors']:.4f}，视野汇总 {idx['field_pool']:.4f}，置换 {idx['shuffled_neighbors']:.4f}。",'几何位置直接参与汇总。检验的是邻域构成恢复，不证明学到纵向状态。',jump('折别结果')],
        [RESP,'GSE246613 非空间','已补测',f"训练阳性率对数损失 {idx['train_prevalence']:.4f}，三项特征基线均更高。",'R 包含 RCB1，非严格 pCR。只有 5 名阴性；不能推断空间重塑增益。',jump('响应诊断')],
        [RESP,'相同基线下的重塑增量','待终点','尚无同来源、同终点、同预算的合格空间与纵向监督比较。','不将真实早期活检当作基线可用输入。',jump('未测清单')]]
    ws = sheet('结论索引','TNBC   /   统一评测与 SOTA 成绩矩阵     ·     2026-12-18',
               f"公开开发：16 行新补测＋3 行历史折外复核   |   原协议外部参照 {len(public)} 行   |   另存历史汇总 {len(history)} 行   |   没有跨协议总榜；未测不记零。",
               ['科学任务','问题','当前状态','可核验结果','解释边界','转到'],[31,25,15,48,46,20],summary,63,1,navy,{2:'gate'})
    for i, (name, text) in enumerate([('外部标杆','仅在原论文与对应公开结果表内比较。留意同名方法的版本、暴露、组织来源和输入时相。'),
                                      ('类别诊断','七类的支持数、汇总 F1 与召回率。细胞汇总指标不代替患者等权主指标。'),
                                      ('历史汇总','上版保留的 7 行诊断，不新开医院病例，不当作本次同折预测。'),
                                      ('证据索引','运行锁、外折分配、报告与预测的 SHA-256；含来源链接和软件版本。')],11):
        ws.set_row(i,31); ws.write_url(i,0,jump(name)[1],cell('link',i%2),jump(name)[0]); ws.merge_range(i,1,i,5,text,caption)
    ws.print_area('A1:F15')
    sheet('开发成绩','01   /   同一技术问题内比较','每行覆盖全部登记患者；预测失败为 0。仅在各自比较组内解读。标记消融、空间位置输入、额外监督改变信息量，不作为同输入架构排名。',
          ['比较组','方法','证据','范围','主指标','分数','参照方法','输入与限制'],[25,28,17,16,20,16,26,46],
          [[r[k] for k in ('group','method','evidence','scope','metric','score','reference','note')] for r in local],41,kinds={5:'primary'})
    paired = [[r[k] for k in ('group','method','reference','improvement','median','lower95','upper95','wins','ties','losses')]+['预设参照'] for r in local if r['improvement'] is not None]
    for key, track, method, ref in [('annotation','stanford_annotation','标记＋真实邻域','标记＋置换邻域'),('neighborhood','stanford_neighborhood','真实位置的近邻','置换位置的近邻')]:
        v = doc['stanford_checks']['true_vs_permuted_'+key]
        paired.append([TRACKS[track][0],method,ref,v['improvement'],v['median'],*v['interval'],v['wins'],v['ties'],v['losses'],'补充负对照'])
    sheet('配对差值','02   /   同一患者上的改善量','正数为改善：F1 用候选减参照，误差用参照减候选。患者成对重采样 5,000 次，种子 20261218。95% 分位区间条件于固定折外预测，不含重拟合；无多重检验或显著性宣称。',
          ['比较组','候选','参照','平均改善 ↑','改善中位数','区间下限','区间上限','改善人数','持平人数','变差人数','类型'],[25,25,25,16,16,16,16,12,12,12,17],paired,37,kinds={3:'primary'})
    def fold_row(r):
        f = json.loads(r['fold_scores']); sizes = doc['splits'][TRACKS[r['protocol']][2]]['outer_sizes']
        return [r['group'],r['method'],r['metric'],' / '.join(map(str,sizes)),*f,*([None]*(5-len(f))),r['score'],r['n_failed']]
    sheet('折别结果','03   /   外折稳定性与覆盖','折号为展示顺序。总分用每折人数加权；不能简单平均大小不同的折。GSE 只有三折，后两格留空。所有折均按患者隔离。',
          ['比较组','方法','指标','各折人数','第 1 折','第 2 折','第 3 折','第 4 折','第 5 折','总分','失败人数'],[26,26,21,26,15,15,15,15,15,15,13],list(map(fold_row,local)),36,kinds={9:'primary'})
    check = doc['stanford_checks']; cats = check['classes']; support = check['support']
    details = []
    for r in doc['rows']:
        if r['track'] != 'stanford_annotation':
            continue
        cm = r['aux']['confusion']; pred = list(map(sum,zip(*cm)))
        f1 = [2*cm[j][j]/(support[j]+pred[j]) for j in range(7)]
        recall = [cm[j][j]/support[j] for j in range(7)]
        details += [[METHODS[r['method']][0], '汇总 F1', r['aux']['pooled_macro_f1'], *f1],
                    [METHODS[r['method']][0], '汇总召回率', sum(recall)/7, *recall]]
    sheet('类别诊断','04   /   Stanford 细胞汇总诊断','列标题下为各类细胞数。宏平均按七类等权。NK 只有 759 个细胞；稀有类需单看，不采用仅由常见类别主导的准确率。患者内出现类别宏 F1 另列于开发成绩。',
          ['标记探针或对照','指标','宏平均']+[f'{c}\n{n:,}' for c,n in zip(cats,support)],[28,18,16,16,16,18,17,16,17,16],details,41)
    gse = [r for r in local if r['protocol']=='gse_static']
    sheet('响应诊断','05   /   GSE246613 来源内 R 与 NR','18 名开发患者，13 R / 5 NR；62 个基线输入包、7,482 个细胞、54 个基因。4 名保留验证患者不参与拟合和评测。AUROC 与 AP 用合并折外概率，阳性固定为 R。',
          ['方法','对数损失 ↓','Brier ↓','AUROC ↑','AP ↑','灵敏度 @0.5','特异度 @0.5','解释'],[29,17,16,16,16,18,18,49],
          [[r[k] for k in ('method','score','brier','auroc','ap','sensitivity_at_05','specificity_at_05')]+['各折阳性率不同，合并 AUROC 不必为 0.5。' if i==0 else '未超过阳性率参照。不反转评分或事后调阈值。'] for i,r in enumerate(gse)],56,1,kinds={1:'primary'})
    area = doc['area_screen']; names = ['基线全组织','基线核心区','基线边缘区','治疗中核心区']
    data = [[names[i],s['phase'],s['region'],s['positive_fields'],s['patients'],s['multiple_fields'],s['cumulative_patients'],s['cumulative_patients']/area['candidate_n']] for i,s in enumerate(area['stages'])]
    ws = sheet('区域覆盖','06   /   TONIC 只做正面积筛查，不作临床入组','仅按 23 人对应的 93 个视野核对面积元数据。独立人数是该行单独达标；累计人数是按原始顺序取交集。有限正面积只是必要条件，不能替代有效组织、真实计数和测量复核。',
              ['顺序及分区','时相','区域键','正面积视野','独立人数','≥2 视野人数','累计人数','累计占比'],[26,20,25,19,18,20,18,18],data,44,1,rust,{7:'pct'})
    for i, text in enumerate(['四项正面积交集 17/23；其中仅 4 人两期核心区均有至少两个正面积视野。单视野无法估视野间变异。',
                              '未使用单细胞计数拟合。需先核基线可知的方案、同器官与病灶、标本、时间窗、面积单位和阈值，再冻结共同患者及折表。',
                              '待检验：全组织＋核心＋计划作为参照，只增加基线边缘密度。主量为参照绝对误差减增强版绝对误差。'],9):
        ws.merge_range(i,0,i,7,text,caption); ws.set_row(i,34)
    ws.print_area('A1:H12')
    sheet('外部标杆','07   /   SOTA 参照矩阵 · 按原协议列示','原文数字保留发表精度；作者表复算不等于本地模型复现。不同目标、队列、读出、预训练暴露、取材窗口不可横排。没有可直接移入核心区密度主实验的分数。',
          ['原比较组','样本 / 输入','方法','指标','成绩','证据','可比性说明','来源'],[27,27,25,19,16,17,52,14],
          [[r[k] for k in ('group','scope','method','metric','score','evidence','note')]+[('查看',r['source'])] for r in public],40,2,blue,{4:'primary'})
    ws = wb.get_worksheet_by_name('外部标杆')
    plain = [style(font_name='Calibri',font_size=11,bold=True,align='right',indent=1,font_color=teal,num_format=fmt) for fmt in ('0.000','0.00')]
    for i, r in enumerate(public,4):
        if r['evidence'] in ('原文表 1','原文图 6','论文摘要'):
            ws.write_number(i,4,r['score'],plain[int(r['task']==RESP)])
    sheet('历史汇总','08   /   归档的开发诊断 · 未新增病例访问','来自上一版工作簿的独立历史汇总；并未确认与本次使用相同输入、定义及折表，不计算跨版患者差值。TONIC 另外三项历史参照已经进入开发成绩，不重复列出。',
          ['原比较组','范围','配置','对数损失 ↓','Brier ↓','AUROC ↑','限制','历史索引'],[24,27,30,16,16,16,45,26],
          [[r[k] for k in ('group','scope','method','score','brier','auroc','note','source')] for r in history],62,2,blue)
    sheet('未测清单','09   /   缺失对照及其启用条件','空白分数表示不具备同协议实测条件，并非模型得分为零。前十项已用合成数据测试实现；尚未获准在真实 CD8 T 密度任务拟合。其他行按方法族归类。',
          ['问题','对照','目标指标','成绩','状态','角色或前置条件','尚缺什么 / 适用边界'],[30,33,20,11,17,37,53],
          [[r[k] for k in ('group','method','metric','score','evidence','scope','note')] for r in missing],48,2,rust,{4:'gate'})
    audit = [['版本','聚合凭证',RECEIPT],['版本','运行设计锁',doc['lock']],['版本','计分复核脚本',doc['verifier_sha256']],['版本','作者表读取程序',doc['aggregate_reader_sha256']],['版本','历史表格',history[0]['sha256']]]
    for k,s in doc['splits'].items():
        audit.append(['患者折表',k+' · '+str(s['outer_sizes']),s['assignment_sha256']])
    for title_, key in [('原始报告','reports'),('折外预测，仅 lqh','oof_sha256'),('运行环境','runtime')]:
        audit.extend([title_,k,v] for k,v in doc[key].items())
    audit.extend([['数据登记',s,(s+' ↗',url)] for s,url in [('Stanford TNBC MIBI','https://zenodo.org/records/14290163'),('TONIC MIBI','https://zenodo.org/records/17065908'),('GSE246613','https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE246613')]])
    sheet('证据索引','10   /   复算与审计线索','所有摘要均为 SHA-256。聚合凭证可随代码保存；个体预测、视野图和训练轨迹只留服务器。所有结果是技术开发或来源内参照，非前瞻性验证。',
          ['证据','版本 / 项目','内容或摘要'],[28,40,112],audit,30,1,navy)
    wb.close()


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',required=True,type=Path,help='new directory, never overwritten')
    cli.add_argument('--xlsx',action='store_true',help='also render XLSX with XlsxWriter')
    args = cli.parse_args()
    doc, records = collect()
    args.out.mkdir(exist_ok=False,parents=True)
    export_csv(args.out/'TNBC_benchmark_matrix_v1.csv',records)
    if args.xlsx:
        render(args.out/'TNBC_SOTA_统一评测矩阵_v1.xlsx',doc,records)
    print('Exported',len(records),'scores and explicit gaps')
