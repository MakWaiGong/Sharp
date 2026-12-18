#!/usr/bin/env python3
"""No-training patient-input smoke: explicit public train NPZ gate, no scaler fit."""
from __future__ import annotations
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
import sys
import traceback
from datetime import datetime
import numpy as np
import torch
from bc_model.feature_registry import FeatureRegistry
from bc_model.multimodal_input import Feature, prepare_input
from bc_model.patient_input_v2 import PatientBlockInput, from_multimodal, build_patient_bags, validate_split_isolation
from bc_model.probe_model import ProbeJointBCModel
from bc_model.joint_model import JointBCModel
from bc_model.schemas import ModelConfig, ObservationBlock

ROOT = Path('/data/yat/BC')
MANIFEST_DIR = ROOT / 'output/output_2nd_full_1209'
ALLOWED = ROOT / 'output/output_1st_full_1208/joint_dev_20261208_v1/prepared/fusion_panel_v1'
EXPECTED = {
    'TNBC_GSE246613': ('baseline', 'rna', 'cell'),
    'HCC_ZENODO_19123188': ('baseline', 'rna', 'spot'),
    'HNSCC_GEOMX_GSE226134': ('unknown', 'probe', 'roi'),
}

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def dump(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')

def gate(row, observations, assignments):
    """Metadata-only authorization: MUST complete before opening NPZ, even to hash."""
    source = row.get('source_id')
    if source not in EXPECTED or row.get('source_role') != 'public':
        raise ValueError('only allowlisted public sources; protected/hospital forbidden')
    if row.get('split') != 'train' or assignments.get(row.get('record_id')) != 'train':
        raise ValueError('only assigned train development records; test/hold forbidden')
    if (row.get('phase'), row.get('modality'), row.get('unit')) != EXPECTED[source]:
        raise ValueError('source phase/modality/unit contract mismatch')
    patient = row.get('patient_key')
    if not isinstance(patient, str) or not patient.startswith(source + '::') or not patient.split('::')[-1]:
        raise ValueError('explicit source-qualified patient required')
    if row.get('isolation_key') != patient or not row.get('identity_evidence'):
        raise ValueError('patient isolation/evidence missing')
    if row.get('record_id') != source + '::' + row.get('sample_id', ''):
        raise ValueError('source/sample/record mismatch')
    for other in observations:
        if other.get('patient_key') == patient or other.get('isolation_key') == patient:
            if other.get('split') != 'train' or assignments.get(other.get('record_id')) != 'train':
                raise ValueError('patient or isolation key crosses splits')
    relative = Path(row.get('path', ''))
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('path containment failed')
    path = (ROOT / relative).resolve(strict=True)
    if not path.is_relative_to(ALLOWED.resolve()) or path.suffix != '.npz':
        raise ValueError('outside exact authorized development subtree')
    if not re.fullmatch('[0-9a-f]{64}', row.get('file_sha256', '')):
        raise ValueError('missing explicit SHA256')
    return path

def load_small(row, observations, assignments):
    path = gate(row, observations, assignments)
    # Same open file descriptor for hashing and parsing; no other payload is opened.
    with path.open('rb') as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
        digest = h.hexdigest()
        if digest != row['file_sha256']:
            raise ValueError('NPZ SHA256 mismatch before np.load')
        f.seek(0)
        with np.load(f, allow_pickle=False) as z:
            x0 = z['x']; keys0 = z['feature_keys']; ids0 = z['unit_ids']
            fm0 = z['feature_mask']
            if x0.ndim != 2 or fm0.dtype != np.bool_:
                raise ValueError('invalid x/mask schema')
            if fm0.shape not in ((x0.shape[1],), x0.shape):
                raise ValueError('mask shape mismatch')
            if len(keys0) != x0.shape[1] or len(ids0) != x0.shape[0]:
                raise ValueError('row/column identifiers are not aligned')
            if len(set(map(str, ids0))) != len(ids0):
                raise ValueError('duplicate source observation IDs')
            n, p = min(12, x0.shape[0]), min(16, x0.shape[1])
            x = np.array(x0[:n, :p], copy=True)
            fm = np.broadcast_to(fm0, x0.shape)[:n, :p].copy()
            keys = list(map(str, keys0[:p])); ids = list(map(str, ids0[:n]))
            if not np.isfinite(x).all():
                raise ValueError('nonfinite source values: no imputation allowed')
            namespace = 'PROBE' if row['modality'] == 'probe' else 'RNA'
            if any(not k.startswith(namespace + ':') for k in keys):
                raise ValueError('feature namespace mismatch')
            original = list(map(str, z['source_feature_keys'][:p])) if 'source_feature_keys' in z.files else keys
            coords = np.array(z['pos'][:n], copy=True).tolist() if 'pos' in z.files else None
            groups = list(map(str, z['group_ids'][:n])) if 'group_ids' in z.files and coords is not None else None
            if coords is not None and (groups is None or not row.get('coordinate_evidence')):
                raise ValueError('coordinates lack explicit provenance/grouping')
    data = prepare_input(source_id=row['source_id'], source_file=str(path),
        transform_version='patient_input_v2_smoke_identity_preserved_v1', modality=row['modality'],
        unit=row['unit'], scale=row['value_transform'], record_ids=ids,
        features=[Feature(key=k, original_id=o) for k, o in zip(keys, original)],
        values=x.tolist(), reasons=np.where(fm, 'observed', 'unknown').tolist(),
        record_present=np.ones(x.shape, dtype=bool).tolist(), coordinates=coords,
        coordinate_unit=row.get('coordinate_unit') if coords is not None else None,
        spatial_groups=groups, patient_id=row['patient_key'], input_phase=row['phase'],
        timepoint='baseline' if row['phase'] == 'baseline' else None)
    assert np.array_equal(np.array(data.feature_mask), fm)
    return row, data, {'path': str(path), 'file_sha256': digest, 'full_shape': list(x0.shape),
        'selected_shape': list(x.shape), 'selected_row_indices': list(range(n)),
        'selected_feature_indices': list(range(p)), 'source_mask_shape': list(fm0.shape),
        'mask_true': int(fm.sum()), 'mask_false': int((~fm).sum()),
        'masked_value_policy': 'retain finite source values, reason unknown, record_present true; never infer absent=zero',
        'input_hash': hashlib.sha256(data.to_json().encode()).hexdigest(),
        'source_phase': row['phase'], 'source_role': row['source_role'], 'split': row['split'],
        'patient_id': row['patient_key'], 'isolation_key': row['isolation_key'],
        'identity_evidence': row['identity_evidence'], 'scale': row['value_transform'],
        'transform': 'identity; prepared source scale preserved; no fit or new log/scaling',
        'feature_keys': keys, 'original_feature_ids': original,
        'spatial_available': data.spatial_ready, 'coordinate_unit': data.coordinate_unit,
        'coordinate_evidence': row.get('coordinate_evidence'),
        'unit': row['unit'], 'modality': row['modality']}

def make_model(registry, model_class=ProbeJointBCModel):
    config = ModelConfig(n_features=registry.n_features, feature_registry_sha256=registry.sha256,
        d_model=16, n_layers_base=1, n_layers_transition=1, n_regions=2,
        n_conditions=1, n_response_endpoints=1, n_assays=4, n_unit_types=4,
        k_neighbors=2, dropout=0.0, use_pi_branch=False)
    return model_class(config, registry, condition_names=['smoke_untrained'],
        response_endpoint_names=['smoke_not_clinical']).eval()

def param_hash(model):
    h = hashlib.sha256()
    for name, t in model.named_parameters():
        h.update(name.encode()); h.update(t.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def execution_block(model, block):
    metadata = dict(block.metadata)
    metadata['condition_names'] = list(model.virtual.condition_names)
    metadata['response_endpoint_names'] = list(model.virtual.response_endpoint_names)
    return replace(block, metadata=metadata)

def tensor_summary(value, path='output', results=None):
    if results is None:
        results = {}
    if isinstance(value, torch.Tensor):
        results[path] = {'shape': list(value.shape), 'finite': bool(torch.isfinite(value).all()), 'requires_grad': value.requires_grad}
    elif isinstance(value, dict):
        mask = value.get('mask')
        for key, child in value.items():
            if key in ('values', 'change', 'uncertainty') and isinstance(child, torch.Tensor) and isinstance(mask, torch.Tensor) and mask.dtype == torch.bool and mask.shape == child.shape:
                results[path + '.' + key] = {'shape': list(child.shape), 'available_count': int(mask.sum()), 'finite_on_available': bool(torch.isfinite(child[mask]).all()), 'requires_grad': child.requires_grad, 'unavailable_values_not_claimed_finite': True}
            else:
                tensor_summary(child, path + '.' + str(key), results)
    elif isinstance(value, (list, tuple)):
        for i, child in enumerate(value):
            tensor_summary(child, path + '.' + str(i), results)
    elif hasattr(value, '__dataclass_fields__'):
        for key in value.__dataclass_fields__:
            tensor_summary(getattr(value, key), path + '.' + key, results)
    return results

def forward_bags(model, item, registry):
    bags = build_patient_bags([item], registry, bag_size=4, n_bags=3, seed=20261216, task='A')
    members, outputs = [], []
    for b in bags.bags:
        meta = b.metadata['patient_input_v2']; idx = meta['selected_indices']
        assert torch.equal(b.x, item.block.x[idx])
        assert torch.equal(b.expanded_feature_mask, item.block.expanded_feature_mask[idx])
        if item.block.pos is not None:
            assert torch.equal(b.pos, item.block.pos[idx])
        members.extend(meta['unit_ids'])
        with torch.no_grad():
            result = model.reconstruct(execution_block(model, b), b.x, b.expanded_feature_mask)
        finite = {k: bool(torch.isfinite(v).all()) for k, v in result.items() if isinstance(v, torch.Tensor)}
        assert finite and all(finite.values())
        assert all(not v.requires_grad for v in result.values() if isinstance(v, torch.Tensor))
        outputs.append({'sample_id': b.sample_id, 'shape': list(b.x.shape),
            'members': meta['unit_ids'], 'selected_indices': idx,
            'namespaces': sorted({registry.keys[i].split(':')[0] for i in b.feature_ids.tolist()}),
            'output_shapes': {k: list(v.shape) for k, v in result.items() if isinstance(v, torch.Tensor)},
            'all_tensor_outputs_finite': finite, 'grad_enabled': False,
            'input_tensor_sha256': hashlib.sha256(b.x.numpy().tobytes()).hexdigest()})
    assert len(members) == len(set(members)), 'bags must not repeat observations'
    patient_forward = {'executed': False, 'reason': 'not a declared baseline input'}
    if item.input_phase == 'baseline':
        c_bags = build_patient_bags([item], registry, bag_size=4, n_bags=3, seed=20261216, task='C')
        assert [b.metadata['patient_input_v2']['unit_ids'] for b in c_bags.bags] == [b.metadata['patient_input_v2']['unit_ids'] for b in bags.bags]
        with torch.no_grad():
            context = model.forward_context([execution_block(model, b) for b in c_bags.bags], transition_mode='disabled')
        model.virtual._require_finite_outputs(context)
        summary = tensor_summary(context)
        assert summary and all(not t['requires_grad'] for t in summary.values())
        assert all(t.get('finite_on_available', t.get('finite', False)) for t in summary.values())
        patient_forward = {'executed': True, 'api': 'ProbeJointBCModel.forward_context -> virtual.forward_patient',
            'bag_builder_task': 'C', 'transition_mode': 'disabled',
            'bag_count': len(c_bags.bags), 'tensor_summary': summary,
            'interpretation': 'random untrained structure/finite smoke only, not valid treatment prediction'}
    return {'patient_forward': patient_forward, 'availability': bags.availability, 'bags': outputs, 'unique_observations': len(members),
        'model_class': type(model).__name__, 'core_class': type(model.core).__name__,
        'forward': 'reconstruct', 'eval': not model.training,
        'bag_limit_note': 'one real ROI only; cannot create 2-4 disjoint nonempty bags without fabrication' if item.block.n_obs == 1 else '3 disjoint bags of 4 real observations'}

def negative(tests, name, fn, expected=None):
    try:
        fn()
    except (ValueError, TypeError) as exc:
        if expected is not None and expected not in str(exc):
            raise AssertionError(f'{name}: expected {expected!r}, got {str(exc)!r}') from exc
        tests.append({'name': name, 'passed': True, 'rejection': str(exc), 'expected_rejection': expected})
    else:
        raise AssertionError('unsafe input accepted: ' + name)

def synthetic(registry_out, tests):
    keys = [f'PROTEIN:SYNTHETIC:marker{i}' for i in range(4)] + [f'IMAGE_EMBEDDING:SYNTHETIC_ENCODER:dim{i}' for i in range(4)]
    registry = FeatureRegistry.from_training_keys(keys, 'synthetic_smoke_only_v1')
    registry.save(registry_out / 'synthetic_registry.json')
    model = make_model(registry)
    before = param_hash(model)
    x = np.arange(48, dtype=np.float32).reshape(12, 4) / 48
    mask = np.ones_like(x, dtype=bool); mask[0, 1] = False
    data = prepare_input(source_id='SYNTHETIC_PROTEIN', source_file='synthetic://protein',
        transform_version='synthetic_fixed_formula_v1', modality='protein', unit='cell',
        scale='predefined_arange_div48_no_fit', record_ids=[f'synthetic_protein_{i}' for i in range(12)],
        features=[Feature(key=k, original_id=k) for k in keys[:4]], values=x.tolist(),
        reasons=np.where(mask, 'observed', 'unknown').tolist(), record_present=np.ones_like(mask).tolist(),
        patient_id='synthetic_patient', input_phase='unknown', timepoint='synthetic_t0')
    protein = from_multimodal(data, registry, sample_id='synthetic_protein', assay_id=0,
        unit_id=0, split='train', isolation_key='synthetic_patient')
    assert not protein.block.expanded_feature_mask[0, 1]
    image_block = ObservationBlock(x=torch.tensor(x), feature_ids=torch.tensor(registry.encode(keys[4:])),
        feature_mask=torch.ones((12, 4), dtype=torch.bool), sample_id='synthetic_embedding',
        patient_id='synthetic_patient', assay_id=1, unit_id=0, modality='image_embedding',
        metadata={'input_phase': 'unknown', 'spatial_unit': 'patch', 'registry_sha256': registry.sha256,
                  'feature_index_scope': 'frozen_train_registry', 'registry_n_features': registry.n_features,
                  'selected_canonical_keys': keys[4:]})
    image = PatientBlockInput(image_block, 'SYNTHETIC_IMAGE', 'synthetic://embedding',
        'synthetic_fixed_formula_v1', 'synthetic_patient', 'synthetic_t0', 'unknown', 'train',
        'synthetic_patient', 'patch', tuple(f'synthetic_patch_{i}' for i in range(12)),
        ('synthetic_patient',) * 12, ('synthetic_t0',) * 12, ('SYNTHETIC_IMAGE',) * 12)
    results = {'protein': forward_bags(model, protein, registry),
               'image_embedding': forward_bags(model, image, registry),
               'synthetic_only': True, 'real_protein_or_embedding_loaded': False,
               'embedding_extractor': 'none; predefined synthetic 4-D features only',
               'raw_image': 'unsupported; not read; no encoder/model download',
               'TONIC_summary': 'not read; never treated as cell data'}
    for split in ['test', 'hold', 'protected']:
        negative(tests, 'api_reject_' + split, lambda s=split: build_patient_bags([replace(protein, split=s)], registry, bag_size=4, n_bags=3))
    first = replace(image, block=replace(image.block, metadata=dict(image.block.metadata, input_phase='baseline')),
                    input_phase='baseline')
    other = replace(first, block=replace(first.block, patient_id='another_patient', sample_id='other_baseline'),
                    patient_id='another_patient', row_patients=('another_patient',)*12,
                    isolation_key='another_patient')
    negative(tests, 'api_reject_cross_patient', lambda: build_patient_bags([first, other], registry, bag_size=4, n_bags=3),
             expected='patient bag mixes patients or splits')
    negative(tests, 'api_reject_cross_split', lambda: validate_split_isolation([protein, replace(protein, split='val')]))
    negative(tests, 'api_reject_mixed_row_patients', lambda: build_patient_bags([replace(protein, row_patients=('another_patient',)+protein.row_patients[1:])], registry, bag_size=4, n_bags=3))
    negative(tests, 'api_reject_unknown_phase_for_C', lambda: build_patient_bags([protein], registry, bag_size=4, n_bags=3, task='C'))
    assert before == param_hash(model)
    results['parameter_hash_unchanged'] = True
    tests.append({'name': 'synthetic_mask_preserved_and_disjoint_bags', 'passed': True})
    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT / 'output/patient_input_v2_smoke_20261216')
    args = parser.parse_args()
    out = args.output
    if out.exists():
        out = out.with_name(out.name + '_' + datetime.now().strftime('%H%M%S_%f'))
    out.mkdir(parents=True, exist_ok=False)
    report = {'status': 'running', 'output_directory': str(out), 'training': False,
        'optimizer_created': False, 'scaler_fit': False, 'checkpoint_loaded': False,
        'interpretation': '随机初始化、未训练；仅 shape/finite/接口连通性，不是有效疗效预测',
        'tests': [], 'read_policy': 'only explicit allowlisted public train development NPZ after metadata gate+SHA256; no hospital/test/hold payload'}
    try:
        torch.set_num_threads(1); torch.manual_seed(20261216); np.random.seed(20261216)
        source_root = Path('/home/yat/BC_model/src/bc_model')
        source_names = ['patient_input_v2.py', 'multimodal_input.py', 'feature_registry.py', 'probe_model.py',
                        'joint_model.py', 'model.py', 'virtual_pipeline.py', 'schemas.py', 'basic_input.py']
        source_hashes = {str(source_root / name): sha(source_root / name) for name in source_names}
        report['source_hashes_before'] = source_hashes
        manifest_path = MANIFEST_DIR / 'A_multisource_development_manifest_v2.json'
        assignment_path = MANIFEST_DIR / 'A_multisource_assignments_v1.json'
        manifest = json.loads(manifest_path.read_text()); assignments = json.loads(assignment_path.read_text())
        assert Path(manifest['data_root']).resolve() == ROOT.resolve() and manifest['task_mode'] == 'a'
        rows = manifest['observations']
        selected = [next(r for r in rows if r['source_id'] == s and r['split'] == 'train') for s in EXPECTED]
        # Negative gate cases cannot open any payload.
        for name, patch in [('test', {'split': 'test'}), ('protected', {'source_role': 'protected'}),
                            ('hospital', {'source_id': 'hospital'}), ('path_escape', {'path': '../escape.npz'}),
                            ('wrong_phase', {'phase': 'post'}), ('wrong_patient', {'patient_key': 'untrusted'})]:
            negative(report['tests'], 'loader_reject_' + name, lambda p=patch: gate(dict(selected[0], **p), rows, assignments))
        inputs = [load_small(r, rows, assignments) for r in selected]
        registry = FeatureRegistry.from_training_keys([f.key for _, d, _ in inputs for f in d.features],
            'patient_input_v2_selected_public_train_union_v1')
        registry.save(out / 'real_train_union_registry.json')
        model = make_model(registry); before = param_hash(model)
        report.update({'registry_sha256': registry.sha256, 'registry_n_features': registry.n_features,
            'registry_scope': 'exact feature-key union of three selected authorized train small blocks; no scaler/statistical fit',
            'one_shared_real_model': True, 'model_class': type(model).__name__,
            'model_config': model.config.to_dict(), 'real_sources': [],
            'input_manifests': {str(manifest_path): sha(manifest_path), str(assignment_path): sha(assignment_path)},
            'script_sha256': sha(__file__), 'torch_version': torch.__version__, 'python': sys.executable})
        for i, (row, data, info) in enumerate(inputs):
            item = from_multimodal(data, registry, sample_id=row['sample_id'], assay_id=i, unit_id=i,
                split='train', isolation_key=row['isolation_key'])
            info.update(forward_bags(model, item, registry)); report['real_sources'].append(info)
            if row['modality'] == 'probe':
                legacy = make_model(registry, JointBCModel)
                negative(report['tests'], 'legacy_JointBCModel_rejects_probe_correct_ProbeJointBCModel_passes',
                    lambda: legacy.reconstruct(execution_block(legacy, item.block), item.block.x, item.block.expanded_feature_mask))
            report['tests'].append({'name': row['source_id'] + '_real_forward_finite_disjoint_mask_preserved', 'passed': True})
        assert before == param_hash(model)
        report['real_parameter_hash_before'] = before
        report['real_parameter_hash_after'] = param_hash(model)
        report['real_parameters_unchanged'] = True
        report['synthetic'] = synthetic(out, report['tests'])
        report['payload_read_set'] = [i['path'] for i in report['real_sources']]
        report['source_hashes_after'] = {p: sha(p) for p in source_hashes}
        assert report['source_hashes_after'] == source_hashes, 'source changed during smoke; rerun after freeze'
        report['source_unchanged_during_smoke'] = True
        report['status'] = 'passed'
    except Exception as exc:
        report['status'] = 'failed'; report['error'] = str(exc); report['traceback'] = traceback.format_exc()
    dump(out / 'report.json', report)
    dump(out / 'test_log.json', {'status': report['status'], 'tests': report['tests'], 'error': report.get('error')})
    command = 'PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/home/yat/BC_model/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /data/conda/miniconda3/envs/yat_bc/bin/python /home/yat/BC_model/tools/smoke_patient_input_v2.py'
    readme = f'''# 患者多包输入 v2 独立 smoke\n\n状态：{report['status']}。\n\n## 运行命令\n```bash\n{command}\n```\n每次创建独立输出，已存在时添加唯一时间后缀，不覆盖报告。\n\n## 真实数据与安全边界\n仅 A_multisource_development_manifest_v2.json 与 A_multisource_assignments_v1.json 中明确 public/train 的 GSE246613、HCC、HNSCC 各一个 NPZ。加载前检验 source、phase、patient、isolation、split、路径 containment，然后同一文件句柄校验 SHA256 再 np.load(allow_pickle=False)。只打开报告 payload_read_set 中的三个 NPZ；不读取医院/test/hold 数据。\n\nGSE/HCC 各取前12个真实 cell/spot、前16特征，切3个不重复的4观测 bag。HNSCC 原文件只有1个 ROI，保留1包16 probe，绝不把 probe 当细胞或复制ROI。HNSCC phase=unknown，只做A重建，不做C疗效前向。\n\n## 接口和模型\n真实数据使用 multimodal_input.prepare_input → patient_input_v2.from_multimodal → build_patient_bags → 同一 ProbeJointBCModel.reconstruct。GSE/HCC额外以task=C构造同一组3个bag，绑定固定执行词表后调用forward_context(transition_mode='disabled')完成患者级聚合，只记录shape/finite；HNSCC不进入C。报告包含接口/桥接/模型等源码运行前后SHA256绑定，必须一致。三源共享选定train特征精确并集的 frozen registry。测试保留 mask、观测成员、坐标和命名空间。source_feature_keys保留原始标识；RNA共用既有JOINT_SYMBOL键，PROBE独立命名空间。旧JointBCModel拒绝probe的对照记录在test_log。\n\n## 不训练、不拟合\n保留prepared NPZ已有尺度，输入桥接为identity；没有调用prepare_development_data，没有scaler fit、优化器、backward、checkpoint或下载。CPU eval + torch.no_grad；比较前后参数hash。输出仅记录shape/finite，不作疗效预测；随机初始化不具备临床有效性。\n\n## 合成覆盖与限制\n蛋白和image_embedding仅合成数据，独立synthetic registry与模型，不冒称真实来源。image_embedding仅代表预提取特征接口；未执行图像编码，原图不支持。TONIC summary没有读取且不当作cell。空间只报告输入可用性，HCC坐标单位仍未验证；不据此声称可靠空间生物学。所有安全拒绝、mask与不重复bag检查见test_log.json；详情、输入hash、类名、维度、成员见report.json。\n'''
    (out / 'README_zh.md').write_text(readme, encoding='utf-8')
    print(json.dumps({'status': report['status'], 'output': str(out), 'tests': len(report['tests']),
        'error': report.get('error')}, ensure_ascii=False))
    if report['status'] != 'passed':
        print(report.get('traceback', '')); return 1
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
