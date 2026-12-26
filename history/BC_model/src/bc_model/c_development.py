"""Frozen GSE246613 source-R/NR C development entry; no test evaluation.

Preflight reads explicit JSON metadata and code only. It never opens NPZs, fits
preprocessing, constructs a model, or proposes splits. Fit is separately gated.
Hashes bind declarations/content; they are not proof of clinical identity.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import unicodedata

from .joint_data import digest, read_json, split_records, validate_manifest
from .joint_split import validate_assignments

SOURCE = 'TNBC_GSE246613'
ENDPOINT = 'GSE246613_source_R_NR'
TRAIN_PATIENTS = ('01', '02', '05', '07', '09', '10', '11', '17', '23', '30',
                  '39', '42', '43', '45', '46', '47', '48', '52')
VALIDATION_PATIENTS = ('04', '12', '19', '26')
PROTECTED_PATIENTS = ('06', '16', '18', '20', '03T1', '03T2')
THREAD_VARS = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')
_NOTICE = ('RESEARCH DEVELOPMENT ONLY; source R/NR is NOT strict pCR; '
           'no test or hospital evaluation and no clinical performance claim')


def _patient(number):
    return SOURCE + '::Patient' + number


def frozen_assignments():
    """Return the frozen 18/4 contract, never a generated random split."""
    return {_patient(n) + '_Base': split for split, numbers in
            (('train', TRAIN_PATIENTS), ('validation', VALIDATION_PATIENTS)) for n in numbers}


def _keys(obj, allowed, required, what):
    if not isinstance(obj, dict) or not required <= obj.keys() or set(obj) - allowed:
        raise ValueError(what + ' has missing or unsupported fields')


def _text(value, what):
    if (not isinstance(value, str) or not value or value != value.strip()
            or len(value) > 4096 or any(unicodedata.category(c).startswith('C') for c in value)):
        raise ValueError('invalid ' + what)
    return value


def _unsafe(value):
    value = unicodedata.normalize('NFKC', str(value)).casefold()
    tokens = set(re.split(r'[^a-z0-9]+', value))
    return bool(tokens & {'test', 'external', 'hospital', 'sealed'}) or 'hospital' in value or '医院' in value


def _identity(value):
    return unicodedata.normalize('NFKC', _text(value, 'identity')).casefold()


def _sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _metadata(path):
    # Only caller-named .json files: never follow a label_locator or auto-discover.
    path = Path(path)
    # Do not stat/open even a caller-supplied hospital/external metadata path.
    # The legitimate identity-only protected_test_roster filename is allowed.
    def forbidden_metadata_path(value):
        text = unicodedata.normalize('NFKC', str(value)).casefold()
        return 'hospital' in text or '医院' in text or 'external' in re.split(r'[^a-z0-9]+', text)
    if forbidden_metadata_path(path) or '..' in path.parts or '\\' in str(path):
        raise ValueError('hospital/external metadata path or traversal prohibited before access')
    resolved = path.resolve(strict=False)
    if forbidden_metadata_path(resolved) or resolved != path.absolute():
        raise ValueError('resolved metadata path is protected or uses a symlink')
    if path.suffix != '.json' or path.is_symlink() or not path.is_file():
        raise ValueError('metadata must be an explicit regular non-symlink JSON file')
    raw = path.read_bytes()
    if len(raw) > 4 * 1024 * 1024:
        raise ValueError('metadata exceeds 4 MiB')
    # Reuse the existing duplicate-key/nonfinite JSON rejection.
    data = read_json(path)
    if path.read_bytes() != raw:
        raise ValueError('metadata changed during read')
    return data, hashlib.sha256(raw).hexdigest()


def _payload_path(value, root):
    value = _text(value, 'payload path')
    path = Path(value)
    if '\\' in value or ':' in value or '..' in path.parts or _unsafe(value):
        raise ValueError('prohibited payload path or path traversal')
    candidate = path if path.is_absolute() else root / path
    # resolve performs filesystem metadata inspection, not payload reads/hashes.
    resolved = candidate.resolve(strict=False)
    if not resolved.is_relative_to(root) or resolved == root or _unsafe(str(resolved)):
        raise ValueError('payload path escapes approved data root or enters protected scope')
    if resolved.suffix != '.npz':
        raise ValueError('only explicitly declared NPZ payloads are supported')
    return str(resolved.relative_to(root))


def _check_roster(roster):
    if not isinstance(roster, list) or not roster:
        raise ValueError('protected roster must be a nonempty identity-only list')
    identities, records = set(), set()
    for row in roster:
        _keys(row, {'patient_key', 'record_id', 'isolation_key', 'partition', 'status'},
              {'patient_key', 'record_id', 'partition', 'status'}, 'protected roster row')
        if row['partition'] != 'test' or row['status'] not in ('protected', 'protected_non_C_candidate'):
            raise ValueError('protected roster must retain test/protected status')
        for field in ('patient_key', 'record_id', 'isolation_key'):
            if field in row:
                identities.add(_identity(row[field]))
        if row['record_id'] in records:
            raise ValueError('duplicate protected record')
        records.add(row['record_id'])
    required = {_patient(n) + '_Base' for n in PROTECTED_PATIENTS}
    if not required <= records:
        raise ValueError('protected roster omits frozen protected records')
    for n in PROTECTED_PATIENTS:
        if _identity(_patient(n)) not in identities:
            raise ValueError('protected roster omits frozen protected patients')
    return identities


def _validate(manifest, assignments, roster, data_root):
    _keys(manifest, {'version', 'data_root', 'scope', 'endpoint_semantics', 'label_encoding',
                     'observations', 'distribution_groups', 'clinical_endpoints'},
          {'version', 'data_root', 'endpoint_semantics', 'label_encoding', 'observations',
           'distribution_groups', 'clinical_endpoints'}, 'development manifest')
    if (manifest['endpoint_semantics'] != ENDPOINT or manifest['label_encoding'] != {'NR': 0, 'R': 1}
            or any(type(v) is not int for v in manifest['label_encoding'].values())):
        raise ValueError('explicit source R/NR semantics and R=1, NR=0 encoding required')
    if 'scope' in manifest:
        _text(manifest['scope'], 'manifest scope')
    if manifest['distribution_groups'] != []:
        raise ValueError('C development forbids B distribution groups')
    protected = _check_roster(roster)
    by_id = validate_manifest(manifest)
    if not isinstance(assignments, dict) or assignments != frozen_assignments():
        raise ValueError('assignments must preserve the frozen 18 train / 4 validation contract')
    if set(by_id) != set(assignments):
        raise ValueError('manifest must contain exactly the 22 frozen development records')
    root_arg = Path(data_root)
    if not root_arg.is_absolute() or '..' in root_arg.parts or _unsafe(str(root_arg)):
        raise ValueError('approved data root must be an absolute non-protected path')
    root = root_arg.resolve(strict=True)
    if not root.is_dir() or _unsafe(str(root)) or Path(manifest['data_root']).resolve(strict=True) != root:
        raise ValueError('manifest data_root must match the explicitly approved root')
    normalized = copy.deepcopy(manifest)
    normalized['data_root'] = str(root)
    seen_paths = set()
    fields = {'record_id', 'source_id', 'sample_id', 'patient_key', 'identity_evidence',
              'isolation_key', 'source_role', 'phase', 'modality', 'unit', 'path',
              'file_sha256', 'value_transform'}
    for row in normalized['observations']:
        _keys(row, fields, fields, 'development observation')
        identities = {_identity(row[k]) for k in ('record_id', 'patient_key', 'isolation_key')}
        if identities & protected:
            raise ValueError('protected patient/isolation/record intersection')
        if (row['source_id'] != SOURCE or row['source_role'] != 'public'
                or row['phase'] != 'baseline' or row['modality'] != 'rna' or row['unit'] != 'cell'):
            raise ValueError('only public GSE baseline RNA cell observations are allowed')
        patient = row['record_id'].removesuffix('_Base')
        if (row['patient_key'] != patient or row['isolation_key'] != patient
                or row['sample_id'] != patient.split('::')[1] + '_Base'):
            raise ValueError('frozen patient/sample/isolation identity mismatch')
        if row['value_transform'] != 'sourceX_scale_unknown_preserved':
            raise ValueError('source scale must remain explicitly unknown and preserved')
        row['path'] = _payload_path(row['path'], root)
        if row['path'] in seen_paths:
            raise ValueError('development records may not share the same payload path')
        seen_paths.add(row['path'])
    covered = set()
    endpoint_fields = {'endpoint_key', 'endpoint_name', 'patient_key', 'source_id',
                       'baseline_record_ids', 'response', 'source_R_NR', 'label_evidence', 'transition_mode'}
    for e in normalized['clinical_endpoints']:
        _keys(e, endpoint_fields, endpoint_fields, 'clinical endpoint')
        if (e['endpoint_name'] != ENDPOINT or e['source_id'] != SOURCE
                or e['endpoint_key'] != e['patient_key'] + '::' + ENDPOINT
                or e['transition_mode'] != 'disabled'):
            raise ValueError('only explicitly named source R/NR endpoint without transition is allowed')
        if e['source_R_NR'] not in ('R', 'NR') or type(e['response']) is not int:
            raise ValueError('unknown source R/NR label')
        if e['response'] != {'R': 1, 'NR': 0}[e['source_R_NR']]:
            raise ValueError('conflicting source R/NR label and encoded response')
        if e['baseline_record_ids'] != [e['patient_key'] + '_Base']:
            raise ValueError('one frozen baseline record per patient is required')
        if covered & set(e['baseline_record_ids']):
            raise ValueError('duplicate endpoint record')
        covered.update(e['baseline_record_ids'])
        # The existing trainer's scheduler requires this key even when disabled.
        e['condition_name'] = None
    if covered != set(by_id) or len(normalized['clinical_endpoints']) != 22:
        raise ValueError('exactly one known source R/NR endpoint per development patient required')
    validate_assignments(split_records(normalized), assignments)
    _class_counts(normalized, assignments)
    return normalized


def _class_counts(manifest, assignments):
    counts = {split: {'R': 0, 'NR': 0} for split in ('train', 'validation')}
    for e in manifest['clinical_endpoints']:
        split = assignments[e['baseline_record_ids'][0]]
        counts[split][e['source_R_NR']] += 1
    if any(min(c.values()) < 1 for c in counts.values()):
        raise ValueError('both classes required in each active development partition')
    return counts


def _inner(manifest, assignments, plan, fold_id):
    """Select a supplied plan; never generate or optimize a split."""
    _keys(plan, {'status', 'scope', 'algorithm', 'required_minimum_patients_per_class',
                 'actual_minimum_patients_per_class', 'supported_by_class_counts', 'folds'},
          {'status', 'scope', 'algorithm', 'folds'}, 'inner plan')
    _text(plan['scope'], 'inner plan scope')
    _text(plan['algorithm'], 'inner plan algorithm')
    if plan['status'] != 'planned_not_executed' or type(fold_id) is not int:
        raise ValueError('explicit preplanned inner fold required')
    folds = plan['folds']
    if not isinstance(folds, list) or len(folds) != 3:
        raise ValueError('frozen inner plan requires three folds')
    train = {r['patient_key'] for r in manifest['observations'] if assignments[r['record_id']] == 'train'}
    all_validation, choices = [], {}
    for fold in folds:
        _keys(fold, {'fold_id', 'fit_patient_keys', 'inner_validation_patient_keys',
                     'fit_class_counts', 'inner_validation_class_counts'},
              {'fold_id', 'fit_patient_keys', 'inner_validation_patient_keys'}, 'inner fold')
        idx = fold['fold_id']
        if type(idx) is not int or idx not in (0, 1, 2) or idx in choices:
            raise ValueError('unique fold IDs 0,1,2 required')
        fit, val = fold['fit_patient_keys'], fold['inner_validation_patient_keys']
        if not isinstance(fit, list) or not isinstance(val, list) or not fit or not val:
            raise ValueError('inner fold needs explicit nonempty patient lists')
        if len(set(fit)) != len(fit) or len(set(val)) != len(val) or set(fit) & set(val) or set(fit + val) != train:
            raise ValueError('inner plan must partition only original train, never original validation')
        inner_assignments = {p + '_Base': 'train' for p in fit}
        inner_assignments.update({p + '_Base': 'validation' for p in val})
        sub = copy.deepcopy(manifest)
        sub['observations'] = [r for r in sub['observations'] if r['record_id'] in inner_assignments]
        sub['clinical_endpoints'] = [e for e in sub['clinical_endpoints'] if e['patient_key'] in train]
        validate_manifest(sub)
        validate_assignments(split_records(sub), inner_assignments)
        counts = _class_counts(sub, inner_assignments)
        for key, split in (('fit_class_counts', 'train'), ('inner_validation_class_counts', 'validation')):
            if key in fold and fold[key] != counts[split]:
                raise ValueError('inner plan class-count declaration conflicts with development metadata')
        choices[idx] = sub, inner_assignments
        all_validation.extend(val)
    if len(all_validation) != len(train) or set(all_validation) != train:
        raise ValueError('each original train patient must appear in inner validation exactly once')
    if fold_id not in choices:
        raise ValueError('unknown preplanned fold')
    return choices[fold_id]


def _checked(manifest_path, assignments_path, protected_roster_path, *, data_root,
             inner_plan_path=None, fold_id=None):
    manifest, mh = _metadata(manifest_path)
    assignments, ah = _metadata(assignments_path)
    roster, rh = _metadata(protected_roster_path)
    active = _validate(manifest, assignments, roster, data_root)
    active_assignments = dict(assignments)
    input_hashes = {'manifest_file_sha256': mh, 'assignments_file_sha256': ah,
                    'protected_roster_file_sha256': rh, 'inner_plan_file_sha256': None}
    if (inner_plan_path is None) != (fold_id is None):
        raise ValueError('inner plan and fold ID must be supplied together')
    if inner_plan_path is not None:
        plan, ph = _metadata(inner_plan_path)
        active, active_assignments = _inner(active, assignments, plan, fold_id)
        input_hashes['inner_plan_file_sha256'] = ph
    code_hashes = {p.name: _sha_file(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
    counts = _class_counts(active, active_assignments)
    sources = [{'source_id': r['source_id'], 'source_role': r['source_role'],
                'record_id': r['record_id'], 'value_transform': r['value_transform'],
                'declared_payload_sha256': r['file_sha256']} for r in manifest['observations']]
    report = {'status': 'metadata_only_preflight_passed', 'metadata_only': True,
        'payloads_read': 0, 'payload_hashes_verified': False, 'preprocessing_fitted': False,
        'model_fitted': False, 'endpoint': ENDPOINT, 'source_id': SOURCE,
        'label_encoding': {'NR': 0, 'R': 1}, 'original_counts': {'train': 18, 'validation': 4},
        'active_counts': {k: sum(v.values()) for k, v in counts.items()}, 'class_counts': counts,
        'protected_records': len(roster), 'protected_intersections': 0,
        'fold_id': fold_id, 'split_policy': 'caller-supplied frozen plan; no repartition',
        **input_hashes, 'manifest_sha256': digest(manifest), 'assignments_sha256': digest(assignments),
        'active_manifest_sha256': digest(active), 'active_assignments_sha256': digest(active_assignments),
        'protected_roster_sha256': digest(roster), 'source_declarations_sha256': digest(sources),
        'feature_axis_sha256': None, 'feature_axis_status': 'not inspected: metadata-only',
        'code_hashes': code_hashes, 'code_sha256': digest(code_hashes), 'notice': _NOTICE}
    return active, active_assignments, report


def preflight(manifest_path, assignments_path, protected_roster_path, *, data_root,
              inner_plan_path=None, fold_id=None):
    """Validate metadata and return aggregates/hashes without loading any payload."""
    return _checked(manifest_path, assignments_path, protected_roster_path,
                    data_root=data_root, inner_plan_path=inner_plan_path, fold_id=fold_id)[2]


def _write(path, value):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def fit(manifest_path, assignments_path, protected_roster_path, *, data_root, output,
        authorize_training=False, model='BC', max_steps=100, seed=0,
        inner_plan_path=None, fold_id=None):
    """Authorized CPU-only from-scratch C fit; no pretrained/test interfaces.

    max_steps is a prespecified hard cap (1..100); final checkpoint, no early
    stopping or search. Only synthetic callers/tests may use synthetic payloads.
    """
    if authorize_training is not True:
        raise PermissionError('fit requires explicit authorize_training=True / --authorize-training')
    if model not in ('BC', 'weakC') or type(max_steps) is not int or not 1 <= max_steps <= 100 or seed != 0 or type(seed) is not int:
        raise ValueError('fixed BC/weakC budget requires seed=0 and 1..100 steps')
    if any(os.environ.get(k) != '1' for k in THREAD_VARS):
        raise ValueError('set OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1 before starting Python')
    target = Path(output)
    if not target.is_absolute() or '..' in target.parts or target.exists() or target.is_symlink():
        raise ValueError('output must be a new absolute directory, never overwrite/reuse')
    if not target.parent.is_dir() or target.parent.resolve() != target.parent or _unsafe(str(target)):
        raise ValueError('output needs an existing nonsymlink, non-protected parent')
    active, assignments, report = _checked(manifest_path, assignments_path, protected_roster_path,
        data_root=data_root, inner_plan_path=inner_plan_path, fold_id=fold_id)
    # Recheck all active path containment before the first payload read. The
    # shared loader repeats containment + hash checks on every actual read.
    root = Path(active['data_root'])
    for row in active['observations']:
        _payload_path(row['path'], root)
    target.mkdir(exist_ok=False)
    budget = {'model': model, 'seed': seed, 'max_optimizer_steps': max_steps,
              'epochs': 20, 'learning_rate': 0.001, 'device': 'cpu',
              'optimizer': 'AdamW', 'weight_decay': 0.01, 'gradient_clip_norm': 1.0,
              'd_model': 16, 'n_regions': 4, 'n_layers_base': 1,
              'n_layers_transition': 1, 'dropout': 0.1,
              'max_units': 128, 'max_features': 54, 'task_mode': 'C',
              'task_weights': {'A': 0.0, 'B': 0.0, 'C': 1.0},
              'selection_policy': 'fixed_epochs', 'checkpoint': 'last_step',
              'weak_max_blocks': 1, 'staig_enabled': False, 'from_scratch': True,
              'normalization': 'existing train-only means/scales; no extra log1p',
              'thread_environment': {k: os.environ[k] for k in THREAD_VARS}}
    _write(target / 'preflight.json', report)
    _write(target / 'budget.json', budget)
    _write(target / 'active_assignments.json', assignments)
    try:
        import torch
        from .joint_data import prepare_development_data
        from .joint_model import JointBCModel
        from .joint_training import train_joint, load_joint_checkpoint, evaluate_joint
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        prepared = prepare_development_data(active, assignments, task_mode='C', max_units=128, max_features=54)
        # Predeclared first-experiment C budget; no validation-driven tuning.
        from dataclasses import replace
        prepared['config'] = replace(prepared['config'], d_model=16, n_regions=4,
            n_layers_base=1, n_layers_transition=1, dropout=0.1,
            use_pi_branch=False, k_neighbors=4).validate()
        for split in ('train', 'validation'):
            bundle = prepared[split + '_data']
            expected = sum(v == split for v in assignments.values())
            if bundle['unavailable'] or len(bundle['observations']) != expected or len(bundle['endpoints']) != expected:
                raise ValueError('no silent dropping of development records/endpoints is allowed')
        if prepared['endpoint_names'] != [ENDPOINT]:
            raise ValueError('prepared response endpoint vocabulary mismatch')
        feature_axes = {o['record_id']: {'canonical': o['block'].metadata['selected_canonical_keys'],
                        'source': o['block'].metadata.get('staig_source_feature_keys')}
                        for split in ('train', 'validation') for o in prepared[split + '_data']['observations']}
        bindings = {**prepared['bindings'], 'c_development_preflight': report, 'budget': budget,
                    'feature_axis_sha256': digest(feature_axes), 'source_code_sha256': report['code_sha256'],
                    'original_assignments_sha256': report['assignments_sha256'], 'notice': _NOTICE}
        if model == 'weakC':
            from .weak_joint_model import WeakJointBCModel
            network = WeakJointBCModel(prepared['config'], prepared['registry'],
                condition_names=prepared['condition_names'], response_endpoint_names=prepared['endpoint_names'],
                endpoint_keys=[(SOURCE, ENDPOINT)], max_blocks=1, seed=seed)
        else:
            network = JointBCModel(prepared['config'], prepared['registry'],
                condition_names=prepared['condition_names'], response_endpoint_names=prepared['endpoint_names'])
        _write(target / 'development_manifest.json', prepared['development_manifest'])
        _write(target / 'preprocessing.json', prepared['preprocessing'])
        _write(target / 'feature_axes.json', feature_axes)
        _write(target / 'data_access_ledger.json', prepared['access_ledger'])
        _write(target / 'bindings.json', bindings)
        prepared['registry'].save(target / 'feature_registry.json')
        result = train_joint(network, prepared['train_data'], validation_data=prepared['validation_data'],
            output_dir=target / 'training', epochs=20, max_optimizer_steps=max_steps,
            lr=0.001, seed=seed, task_mode='C', task_weights=budget['task_weights'],
            device='cpu', bindings=bindings, selection_policy='fixed_epochs')
        checkpoint = Path(result['checkpoint']).resolve(strict=True)
        if not checkpoint.is_relative_to(target / 'training'):
            raise RuntimeError('trainer returned a checkpoint outside the fresh run')
        reloaded, metadata = load_joint_checkpoint(checkpoint, trust_checkpoint=True,
            registry=prepared['registry'], condition_names=prepared['condition_names'],
            response_endpoint_names=[ENDPOINT], device='cpu')
        repeated = evaluate_joint(reloaded, prepared['validation_data'], coverage=metadata['coverage'], seed=seed, task_mode='C')
        if digest(repeated) != digest(result['validation']):
            raise RuntimeError('fresh checkpoint reload did not reproduce validation')
        summary = {'status': 'authorized_development_fit_completed', 'model': model,
            'endpoint': ENDPOINT, 'actual_optimizer_steps': result['actual_optimizer_steps'],
            'checkpoint': str(checkpoint), 'checkpoint_validation_reproduced': True,
            'validation_sha256': digest(repeated), 'active_assignments_sha256': digest(assignments),
            'feature_axis_sha256': digest(feature_axes), 'registry_sha256': prepared['registry'].sha256,
            'budget': budget, 'counts': report['active_counts'], 'notice': _NOTICE}
        _write(target / 'summary.json', summary)
        return summary
    except Exception as exc:
        _write(target / 'failure.json', {'status': 'failed_do_not_resume_or_reuse', 'error_type': type(exc).__name__})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('preflight', 'fit'):
        cmd = sub.add_parser(name)
        cmd.add_argument('--manifest', required=True)
        cmd.add_argument('--assignments', required=True)
        cmd.add_argument('--protected-roster', required=True)
        cmd.add_argument('--data-root', required=True)
        cmd.add_argument('--inner-plan')
        cmd.add_argument('--fold-id', type=int)
        if name == 'fit':
            cmd.add_argument('--authorize-training', action='store_true')
            cmd.add_argument('--output', required=True)
            cmd.add_argument('--model', choices=('BC', 'weakC'), default='BC')
            cmd.add_argument('--max-steps', type=int, default=100)
    args = parser.parse_args(argv)
    kwargs = {'data_root': args.data_root, 'inner_plan_path': args.inner_plan, 'fold_id': args.fold_id}
    try:
        if args.command == 'fit':
            kwargs.update(output=args.output, authorize_training=args.authorize_training,
                          model=args.model, max_steps=args.max_steps)
            result = fit(args.manifest, args.assignments, args.protected_roster, **kwargs)
        else:
            result = preflight(args.manifest, args.assignments, args.protected_roster, **kwargs)
    except (ValueError, PermissionError, OSError) as exc:
        parser.exit(2, 'C development rejected: ' + str(exc) + '\n')
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
