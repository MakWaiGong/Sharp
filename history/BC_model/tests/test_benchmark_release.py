"""Release gates: only synthetic submissions and pinned, non-identifying aggregates."""
import csv
import hashlib
import json
from pathlib import Path

import pytest

from bc_model.task_protocol import REMODELING, RESPONSE


@pytest.fixture
def tools(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'tools'))
    import score_benchmark_oof as scoring
    import export_benchmark_matrix as matrix
    return scoring, matrix


def synthetic(task):
    plan = dict(task=task, source='synthetic', window='future', endpoint='mock', unit='mock', budget='baseline',
                roster_sha256='a'*64, methods=['constant','improved'], reference='constant')
    def records(values, field):
        return [dict(patient='mock_patient_'+str(i), fold='fold_'+str(i%2),
                     reason=None if v is not None else 'missing', **{field:v}) for i,v in enumerate(values)]
    return (plan, records([0,1,0,1,None], 'target'),
            {'constant':records([.5]*4,'value'), 'improved':records([.1,.9,.1,.9],'value')[::-1]})


@pytest.mark.parametrize('task', [REMODELING, RESPONSE])
def test_external_paired_unit_and_privacy(tools, task):
    scoring, _ = tools
    plan, roster, pred = synthetic(task)
    report = scoring.evaluate(plan, roster, pred)
    assert report['n_eligible'] == 4 and report['n_excluded'] == 1
    assert report['rows'][1]['interval'][0] > 0 and report['rows'][1]['wins'] == 4
    assert 'mock_patient_' not in json.dumps(report)
    pred['improved'][0].update(value=None, reason='failed')
    report = scoring.evaluate(plan, roster, pred)
    assert report['failures']['improved'] == 1 and len(report['rows']) == 1
    pred['constant'][0].update(value=None, reason='failed')
    assert scoring.evaluate(plan, roster, pred)['rows'] == []


def test_external_lock_and_budget(tools, tmp_path):
    scoring, _ = tools
    plan, roster, pred = synthetic(RESPONSE)
    def put(name, data):
        p = tmp_path/name
        p.write_text(json.dumps(data), encoding='utf8')
        return p, hashlib.sha256(p.read_bytes()).hexdigest()
    rg, plan['roster_sha256'] = put('mock_roster',roster)
    design, lock = put('mock_design',plan)
    files = [put(k, dict(method=k, design_sha256=lock, predictions=v))[0] for k,v in pred.items()]
    assert scoring.score(design,lock,rg,files)['reference_complete']
    with pytest.raises(ValueError): scoring.score(design,'0'*64,rg,files)
    with pytest.raises(ValueError): scoring.score(design,lock,rg,files[:1])
    with pytest.raises(ValueError): scoring.score(design,lock,rg,files+files)
    wrong, _ = put('other',dict(method='improved', design_sha256='0'*64, predictions=pred['improved']))
    with pytest.raises(ValueError): scoring.score(design,lock,rg,[files[0],wrong])
    altered, _ = put('other_roster',roster[:-1])
    with pytest.raises(ValueError): scoring.score(design,lock,altered,files)


def test_csv_release_has_no_cross_protocol_promotion(tools, tmp_path):
    _, matrix = tools
    doc, rows = matrix.collect('v2')
    assert len(doc['rows']) == 19 and len(rows) == 62
    assert not any(r['admitted_to_formal_task'] or r['protocol']=='legacy_aggregate' for r in rows)
    assert sum(r['protocol']=='not_evaluated' for r in rows)==22
    assert all(bool(r['comparison_key']) == (r['evidence_scope']=='development_control') for r in rows)
    assert sum(r['evidence']=='本次补测' for r in rows) == 16
    assert sum(r['protocol']=='published_native' for r in rows) == 21
    path = tmp_path/'example.csv'
    matrix.export_csv(path,rows)
    with path.open(encoding='utf-8-sig') as f:
        result = list(csv.DictReader(f))
    assert len(result) == len(rows)
    for r in result:
        assert (r['score']=='') == (r['protocol']=='not_evaluated')
        if r['group']==matrix.MAIN_GROUP: assert not r['score']
        if r['protocol'] in matrix.TRACKS:
            sizes = doc['splits'][matrix.TRACKS[r['protocol']][2]]['outer_sizes']
            scores = json.loads(r['fold_scores'])
            assert len(scores)==len(sizes) and sum(sizes)==int(r['n_patients'])
            assert sum(n*v for n,v in zip(sizes,scores))/sum(sizes) == pytest.approx(float(r['score']))
            if r['improvement']:
                assert sum(int(r[k]) for k in ('wins','ties','losses')) == int(r['n_patients'])
    with pytest.raises(FileExistsError): matrix.export_csv(path,rows)
    with pytest.raises(ValueError): matrix.pinned(path,'0'*64)


def test_v3_protocols_sources_and_completeness(tools, tmp_path):
    from collections import Counter
    _, matrix = tools
    doc, rows = matrix.collect()
    assert len(rows) == 215 and len(doc['rows']) == 25
    assert Counter(r['evidence_type'] for r in rows) == dict(
        development=25,paper=30,author_table=27,reaggregated=111,gap=22)
    assert all(not r['admitted_to_formal_task'] for r in rows)
    assert all((r['score'] is None) == (r['protocol_key'] is None) == (r['evidence_type']=='gap') for r in rows)
    assert all(not r['comparison_key'] for r in rows if r['evidence_type'] != 'development')
    assert sum(r['group']==matrix.MAIN_GROUP and r['score'] is None for r in rows)==11
    local = {r['method_id']:r for r in rows if r['evidence_type']=='development'}
    old = [r for r in matrix.collect('v2')[1] if r['protocol'] in matrix.TRACKS]
    assert all(local[r['method_id']]['score']==r['score'] for r in old)
    assert local['marker_dictionary']['protocol_key'] == local['markers_linear']['protocol_key']
    assert local['cellcharter_dictionary']['protocol_key'] != local['marker_dictionary']['protocol_key']
    assert local['quiche_frequency']['comparison_key'] == local['markers_linear']['comparison_key']
    assert all(r['wins']+r['ties']+r['losses']==142 for r in doc['extension']['paired'])
    assert len({r['protocol_key'] for r in rows if r['method']=='IMIREG'}) == 6
    assert len({r['protocol_key'] for r in rows if r['method']=='NicheFlow'}) == 36
    assert next(r for r in rows if r['method']=='VirTues 四簇联合')['score'] == .823
    path = tmp_path/'v3.csv'
    matrix.export_csv(path,rows)
    with path.open(encoding='utf-8-sig') as f:
        assert len(list(csv.DictReader(f))) == len(rows)


@pytest.mark.parametrize('query,change',[
    ('gap', {'score':0.}), ('paper',{'comparison_key':'invalid'}),
    ('reaggregated',{'score':float('nan')}), ('development',{'n_patients':1}),
    ('development',{'comparison_key':None}), ('development',{'metric':'AUROC ↑'}),
])
def test_v3_rejects_evidence_drift(tools,query,change):
    _, matrix = tools
    doc,rows = matrix.collect('v3')
    next(r for r in rows if r['evidence_type']==query).update(change)
    with pytest.raises(ValueError):
        matrix.annotate_v3(rows,doc)


@pytest.mark.parametrize('source', ['hospital_development_v1','NeoTRIP','TONIC_MIBI_ZENODO_17065908'])
def test_clinical_scoring_rejects_unreleased_sources_before_opening_roster(tools, tmp_path, source):
    scoring, _ = tools
    plan, _, _ = synthetic(REMODELING)
    plan['source'] = source
    path = tmp_path/'design.json'
    path.write_text(json.dumps(plan), encoding='utf8')
    with pytest.raises(PermissionError):
        scoring.score(path, hashlib.sha256(path.read_bytes()).hexdigest(), tmp_path/'must_not_open', [])
