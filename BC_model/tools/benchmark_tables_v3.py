"""Read only the two pinned public results archives, without extracting members."""
from itertools import product
import math
from pathlib import Path
import statistics
import zipfile

from audit_benchmark_assets import LOCK, checked, csv_rows
from export_benchmark_matrix import ECO, MAIN, pinned


ASSETS_SHA256 = '534448626eaa2f3cfbe4f8932f4ed0209b0d44601038bfaa926b212d70a3508e'
PROBE_CSV = 'zenodo_release_20261210/benchmark/linear_probe_per_cohort.csv'
PROBE_URL = 'https://zenodo.org/records/25217313'
FLOW_URL = 'https://figshare.com/articles/software/NicheFlow_-_Data_Checkpoints_and_Results/30426610'
COHORTS = {
    'hoch2022multiplexed': 'Hoch',
    'phillips2021immune': 'Phillips',
    'moldoveanu2022spatially': 'Moldoveanu',
    'rigamonti2024integrating': 'Rigamonti',
    'cords2023cancer': 'Cords 2023',
    'schulz2024immucan': 'Schulz',
    'meyer2025stratification': 'Meyer',
    'danenberg2022breast': 'Danenberg',
    'cords2024cancer': 'Cords 2024',
}
PROBES = {'measured markers': '实测标记', 'KRONOS (corrected wrapper)': 'KRONOS 修正接口',
          'CentiGraph': 'CentiGraph'}
FLOW_METRICS = {'test/x/mae': '表达 MAE ↓', 'test/nn_class/f1': '类型 F1 ↑',
                'test/spd/mean': '空间 SPD ↓', 'test/psd/mean': '空间 PSD ↓'}


def _score(row, field):
    value = float(row.get(field) or 'nan')
    if not math.isfinite(value) or value < 0 or (field.endswith('f1') and value > 1):
        raise ValueError(f'Invalid {field}: {value}')
    return value


def _probe_rows(archive, sha, doc):
    if archive.namelist().count(PROBE_CSV) != 1:
        raise ValueError('Expected one per-cohort linear probe table')
    scores, units = {}, {}
    for row in csv_rows(archive, PROBE_CSV):
        cohort, method = row.get('cohort'), row.get('representation')
        if cohort not in COHORTS or method not in PROBES or (cohort, method) in scores:
            raise ValueError(f'Unknown or duplicate probe: {cohort}, {method}')
        counts = tuple(int(row.get(k) or '') for k in ('n_patients', 'n_cells', 'folds'))
        patients, cells, folds = counts
        if not 2 <= folds <= patients <= cells or units.setdefault(cohort, counts) != counts:
            raise ValueError(f'Invalid or inconsistent probe units: {cohort}')
        scores[cohort, method] = _score(row, 'macro_f1')
    if scores.keys() != set(product(COHORTS, PROBES)):
        raise ValueError('Incomplete probe table')

    out, anchors = [], {}
    for cohort, label in COHORTS.items():
        patients, cells, folds = units[cohort]
        subset = 'TNBC 子集 · ' if cohort == 'meyer2025stratification' else ''
        scope = f'{subset}{patients} 个患者标识 · {cells:,} 细胞 · {folds} 折'
        for method, name in PROBES.items():
            out.append(dict(task=ECO, group='CentiGraph｜'+label, scope=scope, method=name,
                            metric='宏 F1 ↑', score=scores[cohort, method], evidence='作者结果表',
                            note=f'{cohort}；线性探针，不是 Stanford 患者等权评测。',
                            source=PROBE_URL, sha256=sha, protocol='published_native'))
    for method, name in PROBES.items():
        mean = statistics.fmean(scores[c, method] for c in COHORTS)
        anchors[method] = {'nine_cohort_equal_mean': mean,
                           'danenberg2022breast': scores['danenberg2022breast', method]}
        out.append(dict(task=ECO, group='CentiGraph｜九队列', scope='9 个队列等权', method=name,
                        metric='宏 F1 ↑', score=mean, evidence='作者表复算',
                        note='上述九队列的线性探针均值；非患者汇总，不重复计为新样本。',
                        source=PROBE_URL, sha256=sha, protocol='published_native'))
    if anchors != doc.get('published_probe_macro_f1'):
        raise ValueError('Probe results differ from v2')
    return out


def _flow_rows(archive, sha, doc):
    combinations = product(('MED', 'MBA', 'ABD'), ('CFM', 'GVFM', 'GLVFM'),
                           ('NicheFlow', 'RPCFlow', 'SPFlow'))
    tables = {f'eval_main/{m}_{o}_{d}.csv': (d, o, m) for d, o, m in combinations}
    members = [n for n in archive.namelist() if n.startswith('eval_main/') and n.endswith('.csv')]
    if sorted(members) != sorted(tables):
        raise ValueError('Missing, duplicate or unexpected dynamics CSV')

    out, anchors = [], {}
    for member, (dataset, objective, method) in tables.items():
        runs = csv_rows(archive, member)
        if len(runs) != 5 or {r.get('run_id') for r in runs} != {'0', '1', '2', '3', '4'}:
            raise ValueError(f'Expected run_id 0..4 exactly once: {member}')
        for field, metric in FLOW_METRICS.items():
            values = [_score(r, field) for r in runs]
            mean, sd = statistics.fmean(values), statistics.stdev(values)
            if (dataset, objective) == ('MED', 'GLVFM') and field != 'test/psd/mean':
                anchors.setdefault(method, {})[field] = mean
            out.append(dict(task=MAIN, group=f'{dataset}｜{objective}',
                            scope='原生测试集 · 5 次运行等权；表中未列时窗', method=method,
                            metric=metric, score=mean, evidence='作者表复算',
                            note=f'{field}；运行间样本 SD={sd:.9g}；原表单位，未缩放。',
                            source=FLOW_URL, sha256=sha, protocol='published_native'))
    if anchors != doc.get('published_med_glvfm_five_run_mean'):
        raise ValueError('MED GLVFM results differ from v2')
    return out


def collect_tables(root: Path, doc: dict) -> list[dict]:
    """Replace v2's 15 CentiGraph/MED rows with 138 original-protocol references."""
    root = root.resolve(strict=True)
    artifacts = pinned(LOCK, ASSETS_SHA256)['artifacts']
    rows = []
    for kind, read in (('published_probe_results', _probe_rows),
                       ('published_dynamics_results', _flow_rows)):
        entry, = (a for a in artifacts if a['kind'] == kind)
        path = checked(root, entry['path'], entry['sha256'], entry['bytes'])
        with zipfile.ZipFile(path) as archive:
            rows.extend(read(archive, entry['sha256'], doc))
    if len(rows) != 138 or len({(r['group'], r['method'], r['metric']) for r in rows}) != 138:
        raise ValueError('Expected 138 distinct published results')
    return rows
