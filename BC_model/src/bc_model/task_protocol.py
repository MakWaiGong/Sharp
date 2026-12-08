"""Declarative three-group research protocol; no training or data loading.

This guard applies only to callers that explicitly use it. It does not alter the
existing training CLI, verify clinical identity/labels, inspect source files, or
prove that declarations are true. Hashes detect accidental changes, not forgery.
Patients, source aliases, and source overlap must be independently audited.
"""
from __future__ import annotations

import copy
import hashlib
import json
import posixpath
import unicodedata

VERSION = 'bc_task_protocol_v1'
MODEL_VERSION = 'bc_task_models_v1'
TASKS = ('A', 'B', 'C')
TASK_OUTPUTS = {
    'A': ('spatial_domains', 'embedding', 'expression_denoising', 'microenvironment_metrics',
          'cell_composition', 'expression_superresolution'),
    'B': ('post_distribution',),
    'C': ('patient_response',),
}
SECONDARY_OUTPUTS = frozenset(('cell_composition', 'expression_superresolution'))
PHYSICAL_OUTPUTS = frozenset(('spatial_domains', 'microenvironment_metrics', 'expression_superresolution'))
SPLITS = frozenset(('train', 'validation', 'test', 'external'))
PHASES = frozenset(('baseline', 'on_treatment', 'post', 'unknown'))
HOSPITAL = 'hospital_tnbc_40'
_HOSPITAL_ALIASES = (HOSPITAL, 'TNBC_hospital_40', '/data/yat/BC/TNBC_hospital_40')


def _canonical(value):
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                          allow_nan=False).encode('utf-8')
    except (TypeError, ValueError, UnicodeError) as exc:
        raise ValueError('value must be finite, JSON-serializable data') from exc


def _digest(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _text(value, field):
    if not isinstance(value, str) or not value or value != value.strip() or len(value) > 1024:
        raise ValueError(field + ' must be a nonempty trimmed string')
    if any(unicodedata.category(c).startswith('C') for c in value):
        raise ValueError(field + ' contains a control character')
    if value.casefold() in ('unknown', 'none', 'null', 'nan', 'n/a', 'na', 'unavailable',
                            'missing', 'placeholder', 'tbd', '?', '-', '未知', '未填写'):
        raise ValueError(field + ' is a placeholder')
    return value


def _optional_text(value, field):
    return None if value is None else _text(value, field)


def _object(value, field, required, allowed=None):
    if not isinstance(value, dict) or not set(required) <= set(value):
        raise ValueError(field + ' is missing required fields or not an object')
    if allowed is not None and set(value) - set(allowed):
        raise ValueError(field + ' contains unsupported fields: ' + ', '.join(sorted(set(value) - set(allowed))))
    return value


def _list(value, field):
    if not isinstance(value, list):
        raise ValueError(field + ' must be an array')
    return value


def _unique_strings(value, field):
    values = [_text(v, field) for v in _list(value, field)]
    if len(values) != len(set(values)):
        raise ValueError(field + ' contains duplicates')
    return values


def _source_alias(value):
    return _text(value, 'source alias').replace('\\', '/').rstrip('/').casefold()


def _modality_family(value):
    # Protocol convention: the literal 'expression' is an RNA alias, not a
    # generic claim about all expression assays. Provenance remains an audit duty.
    value = _text(value, 'modality').casefold()
    return 'rna' if value in ('rna', 'transcriptomics', 'expression') else value


def _hospital_marker(value):
    if not isinstance(value, str):
        return False
    path = posixpath.normpath(value.replace('\\', '/')).casefold()
    return any(part in (HOSPITAL, 'tnbc_hospital_40') for part in path.split('/'))


def _source_index(catalog):
    """Return explicit alias map and source metadata; no filesystem resolution."""
    entries = {HOSPITAL: {'source_id': HOSPITAL, 'role': 'sealed_external'}}
    aliases = {_source_alias(a): HOSPITAL for a in _HOSPITAL_ALIASES}
    if catalog is None:
        return aliases, entries
    _object(catalog, 'catalog', ('sources',))
    seen = set()
    for source in _list(catalog['sources'], 'catalog.sources'):
        _object(source, 'catalog source', ('source_id', 'aliases', 'role'))
        sid = _text(source['source_id'], 'catalog source_id')
        key = _source_alias(sid)
        if key in seen:
            raise ValueError('duplicate catalog source_id')
        seen.add(key)
        role = source['role']
        if role not in ('public', 'external', 'sealed_external'):
            raise ValueError('invalid source role')
        canonical = HOSPITAL if _hospital_marker(sid) else aliases.get(key, sid)
        if _hospital_marker(source.get('path')) and (sid != HOSPITAL or role != 'sealed_external'):
            raise ValueError('hospital path cannot be registered as a public source')
        if canonical == HOSPITAL and (sid != HOSPITAL or role != 'sealed_external'):
            raise ValueError('hospital must use its canonical ID and sealed_external role')
        if canonical != HOSPITAL and canonical in entries:
            raise ValueError('duplicate catalog source')
        if canonical == HOSPITAL and HOSPITAL in entries and entries[HOSPITAL].get('_declared'):
            raise ValueError('duplicate hospital source')
        if 'isolation_group' in source:
            _optional_text(source['isolation_group'], 'source isolation_group')
        if 'tasks' in source and not isinstance(source['tasks'], dict):
            raise ValueError('source tasks must be an object')
        for alias in [sid] + _unique_strings(source['aliases'], 'source aliases'):
            alias_key = _source_alias(alias)
            if _hospital_marker(alias) and canonical != HOSPITAL:
                raise ValueError('hospital alias cannot be registered as a public source')
            existing = aliases.get(alias_key)
            if existing is not None and existing != canonical:
                raise ValueError('catalog alias collision')
            aliases[alias_key] = canonical
        entries[canonical] = dict(source, _declared=True)
    return aliases, entries


def _source_task_status(source, task):
    tasks = source.get('tasks', {})
    value = tasks.get(task)
    if isinstance(value, dict):
        value = value.get('status')
    if value is None:
        return 'unknown'
    if value not in ('available', 'candidate', 'exploratory', 'unavailable', 'unknown'):
        raise ValueError('invalid source task status for ' + task)
    return value


def _model_index(models):
    _object(models, 'models', ('version', 'models'))
    if models['version'] != MODEL_VERSION:
        raise ValueError('unsupported model catalog version')
    out, names = {}, set()
    for model in _list(models['models'], 'models.models'):
        _object(model, 'model', ('model_id', 'native_tasks', 'extension_tasks',
                                 'native_outputs', 'extension_outputs', 'required_inputs',
                                 'execution_status', 'evidence', 'limitations'))
        name = _text(model['model_id'], 'model_id')
        if name.casefold() in names:
            raise ValueError('duplicate model_id')
        names.add(name.casefold())
        for kind in ('native', 'extension'):
            tasks = _unique_strings(model[kind + '_tasks'], kind + '_tasks')
            if any(task not in TASKS for task in tasks):
                raise ValueError('unknown model task')
            outputs = model[kind + '_outputs']
            if not isinstance(outputs, dict) or set(outputs) - set(tasks):
                raise ValueError(kind + '_outputs must refer to declared tasks')
            for task, values in outputs.items():
                values = _unique_strings(values, kind + '_outputs.' + task)
                if any(value not in TASK_OUTPUTS[task] for value in values):
                    raise ValueError('unknown output for task ' + task)
        _unique_strings(model['required_inputs'], 'required_inputs')
        _text(model['execution_status'], 'execution_status')
        if 'supports_staig_fusion' in model and type(model['supports_staig_fusion']) is not bool:
            raise ValueError('supports_staig_fusion must be boolean')
        if not _unique_strings(model['evidence'], 'model evidence'):
            raise ValueError('model capability evidence must not be empty')
        _unique_strings(model['limitations'], 'model limitations')
        by_output = model.get('required_inputs_by_output', {})
        if not isinstance(by_output, dict) or set(by_output) - set(TASKS):
            raise ValueError('invalid required_inputs_by_output')
        for task, outputs in by_output.items():
            if not isinstance(outputs, dict) or set(outputs) - set(TASK_OUTPUTS[task]):
                raise ValueError('invalid output-specific input requirements')
            for inputs in outputs.values():
                _unique_strings(inputs, 'output required_inputs')
        out[name] = model
    return out


class _Union:
    def __init__(self, size):
        self.parents = list(range(size))

    def find(self, x):
        while self.parents[x] != x:
            self.parents[x] = self.parents[self.parents[x]]
            x = self.parents[x]
        return x

    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parents[b] = a


def _join_key(union, seen, key, index):
    if key is not None:
        if key in seen:
            union.join(seen[key], index)
        else:
            seen[key] = index


def validate_manifest(manifest, catalog=None):
    """Validate declared facts; return a detached manifest with canonical source IDs.

    Drafts may have null assignments. Unknown patients force the entire source to
    one isolation component, including known patients. Catalog isolation groups,
    shared patient keys and shared isolation keys also link components. These are
    declarations, not evidence that unlinked real patients are independent.
    """
    _canonical(manifest)
    result = copy.deepcopy(manifest)
    _object(result, 'manifest', ('version', 'status', 'records', 'pairs', 'policy', 'common_test'),
            ('version', 'status', 'records', 'pairs', 'policy', 'common_test', 'common_exclusions',
             'catalog_sha256', 'models_sha256', 'digest'))
    if result['version'] != VERSION or result['status'] not in ('draft', 'frozen'):
        raise ValueError('invalid manifest version or status')
    if result['status'] == 'draft' and set(result) & {'catalog_sha256', 'models_sha256', 'digest'}:
        raise ValueError('draft cannot contain freeze hashes')
    aliases, sources = _source_index(catalog)
    records = _list(result['records'], 'records')
    if not records and result['status'] != 'draft':
        raise ValueError('frozen records must not be empty')
    if len(records) > 100000:
        raise ValueError('too many records')
    by_id, by_sample, source_records, unknown_sources = {}, {}, {}, set()
    union = _Union(len(records))
    patients, isolations = {}, {}
    record_fields = ('source_id', 'record_id', 'sample_id', 'patient_key', 'identity_evidence',
                     'isolation_key', 'phase', 'modality', 'split', 'has_coordinates',
                     'response_evidence', 'eligibility')
    for i, row in enumerate(records):
        _object(row, 'record', record_fields, record_fields + ('available_inputs',))
        source = _text(row['source_id'], 'source_id')
        sid = HOSPITAL if _hospital_marker(source) else aliases.get(_source_alias(source))
        if sid is None:
            if catalog is not None:
                raise ValueError('source not present in catalog: ' + source)
            sid = source
            sources.setdefault(sid, {'source_id': sid, 'role': 'public'})
        row['source_id'] = sid
        record_id = _text(row['record_id'], 'record_id')
        if record_id in by_id:
            raise ValueError('record_id must be globally unique')
        by_id[record_id] = row
        sample = _text(row['sample_id'], 'sample_id')
        patient = _optional_text(row['patient_key'], 'patient_key')
        evidence = _optional_text(row['identity_evidence'], 'identity_evidence')
        isolation = _optional_text(row['isolation_key'], 'isolation_key')
        _optional_text(row['response_evidence'], 'response_evidence')
        if patient is not None and evidence is None:
            raise ValueError('known patient_key requires identity_evidence')
        if patient is None:
            if isolation is None:
                raise ValueError('unknown patient requires an isolation_key')
            unknown_sources.add(sid)
        if row['phase'] not in PHASES:
            raise ValueError('invalid phase')
        _text(row['modality'], 'modality')
        if row['split'] is not None and row['split'] not in SPLITS:
            raise ValueError('invalid split')
        if row['has_coordinates'] is not None and type(row['has_coordinates']) is not bool:
            raise ValueError('has_coordinates must be boolean or null')
        if 'available_inputs' in row:
            _unique_strings(row['available_inputs'], 'available_inputs')
        role = sources[sid]['role']
        if role in ('external', 'sealed_external') and row['split'] not in (None, 'external'):
            raise ValueError('external source cannot be assigned to train, validation or internal test')
        eligibility = _object(row['eligibility'], 'eligibility', TASKS, TASKS)
        for task in TASKS:
            item = _object(eligibility[task], 'eligibility.' + task, ('status', 'reason'), ('status', 'reason'))
            if item['status'] not in ('available', 'unavailable', 'unknown'):
                raise ValueError('invalid eligibility status')
            _text(item['reason'], 'eligibility reason')
            if item['status'] == 'available' and _source_task_status(sources[sid], task) == 'unavailable':
                raise ValueError('record eligibility contradicts unavailable source task')
            if item['status'] == 'available' and row['phase'] != 'baseline':
                raise ValueError('task input must be baseline; follow-up is a separate target')
        if eligibility['C']['status'] == 'available' and (patient is None or row['response_evidence'] is None):
            raise ValueError('patient response requires patient identity and outcome evidence')
        sample_key = (sid, sample)
        if sample_key in by_sample:
            previous = by_sample[sample_key]
            if previous['patient_key'] != patient or previous['phase'] != row['phase']:
                raise ValueError('one source/sample cannot identify different patients or phases')
        else:
            by_sample[sample_key] = row
        source_records.setdefault(sid, []).append(i)
        _join_key(union, patients, patient, i)
        _join_key(union, isolations, isolation, i)
    # Only an unknown patient triggers source-level locking. If related sources
    # share an isolation_group, include all of them in that same locked component.
    # Known independent patients from an audited source may otherwise be split.
    for sid in unknown_sources:
        group = sources[sid].get('isolation_group')
        related = [name for name in source_records
                   if name == sid or (group is not None and sources[name].get('isolation_group') == group)]
        indices = [i for name in related for i in source_records[name]]
        for i in indices[1:]:
            union.join(indices[0], i)
    assigned = {}
    for i, row in enumerate(records):
        split = row['split']
        if split is not None:
            key = union.find(i)
            if key in assigned and assigned[key] != split:
                raise ValueError('patient or isolation component crosses splits')
            assigned[key] = split
    paired = set()
    for pair in _list(result['pairs'], 'pairs'):
        _object(pair, 'pair', ('baseline_record_id', 'followup_record_id', 'same_organ', 'evidence'),
                ('baseline_record_id', 'followup_record_id', 'same_organ', 'evidence'))
        if pair['same_organ'] is not True:
            raise ValueError('B pair requires a same-organ declaration and supporting evidence')
        base_id = _text(pair['baseline_record_id'], 'baseline_record_id')
        follow_id = _text(pair['followup_record_id'], 'followup_record_id')
        _text(pair['evidence'], 'pair evidence')
        if base_id in paired or base_id not in by_id or follow_id not in by_id or base_id == follow_id:
            raise ValueError('invalid or duplicate baseline pair')
        base, follow = by_id[base_id], by_id[follow_id]
        if base['phase'] != 'baseline' or follow['phase'] not in ('on_treatment', 'post'):
            raise ValueError('pair requires baseline and later phase')
        if _modality_family(base['modality']) != _modality_family(follow['modality']):
            raise ValueError('B pair modality mismatch; cross-modal comparison requires an independent explicit extension')
        if not base['patient_key'] or base['patient_key'] != follow['patient_key']:
            raise ValueError('pair requires one audited patient_key')
        if base['sample_id'] == follow['sample_id'] and base['source_id'] == follow['source_id']:
            raise ValueError('pair requires distinct biological samples')
        if base['eligibility']['B']['status'] != 'available':
            raise ValueError('pair baseline must declare B available')
        paired.add(base_id)
    for row in records:
        if row['eligibility']['B']['status'] == 'available' and row['record_id'] not in paired:
            raise ValueError('B requires an audited baseline/follow-up pair')
    policy = _object(result['policy'], 'policy',
                     ('validation_mode', 'preprocessing', 'model_selection', 'metrics', 'overlap_audit'),
                     ('validation_mode', 'preprocessing', 'model_selection', 'metrics', 'overlap_audit', 'overlap_audit_status'))
    if policy['validation_mode'] not in (None, 'required', 'fixed_hyperparameters'):
        raise ValueError('invalid validation_mode')
    if policy.get('overlap_audit_status') not in (None, 'audited', 'unresolved'):
        raise ValueError('invalid overlap_audit_status')
    for field in ('preprocessing', 'model_selection', 'metrics', 'overlap_audit'):
        _optional_text(policy[field], 'policy.' + field)
    common = _object(result['common_test'], 'common_test', TASKS, TASKS)
    exclusions = _object(result.get('common_exclusions', {task: [] for task in TASKS}),
                         'common_exclusions', TASKS, TASKS)
    for task in TASKS:
        common_ids = _unique_strings(common[task], 'common_test.' + task)
        for rid in common_ids:
            if rid not in by_id or by_id[rid]['split'] != 'test' or by_id[rid]['eligibility'][task]['status'] != 'available':
                raise ValueError('common test IDs must be eligible internal test baselines')
        excluded_ids = set()
        for item in _list(exclusions[task], 'common_exclusions.' + task):
            _object(item, 'common exclusion', ('record_id', 'reason'), ('record_id', 'reason'))
            rid = _text(item['record_id'], 'common exclusion record_id')
            _text(item['reason'], 'common exclusion reason')
            if rid in excluded_ids or rid in common_ids:
                raise ValueError('common test and exclusions must be disjoint and unique')
            if rid not in by_id or by_id[rid]['split'] != 'test' or by_id[rid]['eligibility'][task]['status'] != 'available':
                raise ValueError('excluded IDs must be eligible internal test baselines')
            excluded_ids.add(rid)
    return result


def freeze_manifest(manifest, catalog, models):
    """Explicitly freeze selected assignments, models, source catalog and policies.

    This returns an in-memory copy; it does not write, split patients or train.
    Digest is an integrity checksum, not a cryptographic signature.
    """
    if catalog is None or models is None:
        raise ValueError('freeze requires explicit source and model catalogs')
    doc = validate_manifest(manifest, catalog)
    if doc['status'] != 'draft':
        raise ValueError('only a draft can be frozen')
    index = _model_index(models)
    if not index:
        raise ValueError('freeze requires at least one declared model')
    policy = doc['policy']
    if policy['validation_mode'] is None or any(policy[k] is None for k in ('preprocessing', 'model_selection', 'metrics', 'overlap_audit')):
        raise ValueError('freeze requires explicitly selected preprocessing, model, metric and overlap policies')
    if len({row['source_id'] for row in doc['records']}) > 1 and policy.get('overlap_audit_status') != 'audited':
        raise ValueError('freeze across sources requires an explicit overlap audit declaration')
    if not doc['records']:
        raise ValueError('freeze requires explicitly assigned records')
    if any(row['split'] is None for row in doc['records']):
        raise ValueError('freeze requires every record split to be explicitly assigned')
    splits = {row['split'] for row in doc['records']}
    required = {'train', 'test'}
    if policy['validation_mode'] == 'required':
        required.add('validation')
    if not required <= splits:
        raise ValueError('freeze requires train/test and the selected validation policy')
    exclusions = doc.get('common_exclusions', {task: [] for task in TASKS})
    for task in TASKS:
        eligible = {r['record_id'] for r in doc['records']
                    if r['split'] == 'test' and r['eligibility'][task]['status'] == 'available'}
        declared = set(doc['common_test'][task]) | {entry['record_id'] for entry in exclusions[task]}
        if eligible != declared:
            raise ValueError('common test plus explicit exclusions must cover all eligible test IDs for ' + task)
    doc['status'] = 'frozen'
    doc['catalog_sha256'] = _digest(catalog)
    doc['models_sha256'] = _digest(models)
    doc['digest'] = _digest(doc)
    return doc


def verify_frozen(manifest, catalog, models):
    """Verify freeze hashes and revalidate declarations before constructing a plan."""
    if catalog is None or models is None:
        raise ValueError('frozen verification requires both catalogs')
    if not isinstance(manifest, dict) or manifest.get('status') != 'frozen':
        raise ValueError('a frozen manifest is required')
    expected = manifest.get('digest')
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError('missing freeze digest')
    payload = {k: v for k, v in manifest.items() if k != 'digest'}
    if _digest(payload) != expected or manifest.get('catalog_sha256') != _digest(catalog) or manifest.get('models_sha256') != _digest(models):
        raise ValueError('frozen manifest or catalog digest mismatch')
    _model_index(models)
    doc = validate_manifest(manifest, catalog)
    if doc != manifest:
        raise ValueError('frozen source identifiers are not canonical')
    # Reapply freeze checks too; hashes alone are not proof of valid construction.
    draft = {k: copy.deepcopy(v) for k, v in doc.items() if k not in ('digest', 'catalog_sha256', 'models_sha256')}
    draft['status'] = 'draft'
    rebuilt = freeze_manifest(draft, catalog, models)
    if rebuilt != manifest:
        raise ValueError('frozen manifest is not reproducible')
    return doc


def route_capability(models, model_id, task, output_kind, *, mode='native', use_staig=False):
    """Return declared capability, not an assertion that a model is integrated."""
    index = _model_index(models)
    if task not in TASKS or output_kind not in TASK_OUTPUTS[task] or mode not in ('native', 'extension') or type(use_staig) is not bool:
        raise ValueError('invalid task, output, mode or STAIG flag')
    _text(model_id, 'model_id')
    model = index.get(model_id)
    reason = None
    if model is None:
        reason = 'model not registered'
    elif use_staig and mode != 'extension':
        reason = 'STAIG fusion is an extension, never native'
    elif use_staig and model_id != 'BCModel_STAIG' and model.get('supports_staig_fusion') is not True:
        reason = 'STAIG fusion is not declared for this model'
    elif task not in model[mode + '_tasks'] or output_kind not in model[mode + '_outputs'].get(task, []):
        reason = 'model does not declare this task/output in the requested mode'
    result = {'model_id': model_id, 'task': task, 'output_kind': output_kind,
              'status': 'unavailable' if reason else mode, 'reason': reason,
              'primary_three_group_output': output_kind not in SECONDARY_OUTPUTS,
              'execution_status': None if model is None else model['execution_status']}
    return result


def _missing_requirements(row, required):
    available = set(row.get('available_inputs', []))
    # Free-form claims cannot override measured-position or RNA modality fields.
    available.discard('spatial_coordinates')
    available.discard('gene_expression')
    if row['has_coordinates'] is True:
        available.add('spatial_coordinates')
    if _modality_family(row['modality']) == 'rna':
        available.add('gene_expression')
    return sorted(set(required) - available)


def build_run_plan(manifest, catalog, models, *, model_id, task, output_kind,
                   mode='native', use_staig=False, scope='common_test',
                   external_record_ids=None, evaluation_mode=None):
    """Construct a non-executing evaluation plan from frozen IDs only.

    Common-test IDs are fixed in the frozen manifest and cannot be overridden.
    External IDs may be explicitly selected only after freeze. Requirements that
    cannot be verified from audited declarations cause unavailable, not filtering.
    """
    doc = verify_frozen(manifest, catalog, models)
    if scope not in ('common_test', 'external') or evaluation_mode not in ('inductive', 'transductive'):
        raise ValueError('invalid scope or evaluation mode')
    if scope == 'common_test' and external_record_ids is not None:
        raise ValueError('common test cannot be overridden or reduced')
    if scope == 'external' and external_record_ids is None:
        raise ValueError('external evaluation requires explicit record IDs')
    route = route_capability(models, model_id, task, output_kind, mode=mode, use_staig=use_staig)
    by_id = {r['record_id']: r for r in doc['records']}
    ids = list(doc['common_test'][task]) if scope == 'common_test' else _unique_strings(external_record_ids, 'external_record_ids')
    expected_split = 'test' if scope == 'common_test' else 'external'
    for rid in ids:
        if rid not in by_id or by_id[rid]['split'] != expected_split or by_id[rid]['eligibility'][task]['status'] != 'available':
            raise ValueError('plan ID is not an eligible record in the selected split')
    targets = {p['baseline_record_id']: p['followup_record_id'] for p in doc['pairs']}
    missing = {}
    model = _model_index(models).get(model_id)
    if model is not None and route['status'] != 'unavailable':
        # The general required_inputs in the model catalog is descriptive prose.
        # Never claim those strings have been machine-verified. Optional explicit
        # output-specific tokens can rule out records, not prove provenance.
        required = model.get('required_inputs_by_output', {}).get(task, {}).get(output_kind, [])
        for rid in ids:
            lacks = _missing_requirements(by_id[rid], required)
            needs_positions = use_staig or (task == 'A' and output_kind in PHYSICAL_OUTPUTS)
            if needs_positions and by_id[rid]['has_coordinates'] is not True and 'spatial_coordinates' not in lacks:
                lacks.append('spatial_coordinates')
            if lacks:
                missing[rid] = sorted(lacks)
    reason = route['reason']
    if not ids:
        reason = reason or 'no predeclared eligible IDs'
    if missing:
        reason = reason or 'required inputs are unverified or unavailable for at least one fixed record'
    if task == 'B' and len({_modality_family(by_id[rid]['modality']) for rid in ids}) > 1:
        mismatch = 'B distribution inputs have mixed modality families; separate explicit analyses are required'
        reason = mismatch if reason is None else reason + '; ' + mismatch
    if reason:
        route['status'], route['reason'] = 'unavailable', reason
    return {'route': route, 'scope': scope, 'evaluation_mode': evaluation_mode,
            'inductive_independence_claimed': False,
            'input_record_ids': ids,
            'target_record_ids': [targets[rid] for rid in ids] if task == 'B' else [],
            'eligible_test_record_ids': [row['record_id'] for row in doc['records']
                                         if row['split'] == 'test' and row['eligibility'][task]['status'] == 'available'],
            'excluded_test_records': copy.deepcopy(doc.get('common_exclusions', {}).get(task, [])),
            'missing_inputs': missing, 'input_audit_status': 'pending_input_audit',
            'descriptive_required_inputs': [] if model is None else model['required_inputs'],
            'manifest_digest': doc['digest'], 'executes_model': False,
            'note': 'Plan only; no fitting or adaptation on test/external data is authorized. Clinical provenance and model integration require independent audit; hashes are not signatures.'}


def authorize_operation(manifest, catalog, models, *, operation, record_ids, evaluation_mode=None, task=None):
    """Guard prospective operations; the returned declaration executes nothing."""
    doc = verify_frozen(manifest, catalog, models)
    ids = _unique_strings(record_ids, 'record_ids')
    if not ids:
        raise ValueError('operation requires nonempty record_ids')
    by_id = {r['record_id']: r for r in doc['records']}
    if any(rid not in by_id for rid in ids):
        raise ValueError('unknown record ID')
    fit = {'pretrain', 'feature_fit', 'preprocessing_fit', 'model_fit', 'staig_fit'}
    select = {'model_selection', 'calibration', 'threshold'}
    evaluation = {'internal_evaluation', 'external_evaluation'}
    supervised = {'model_fit'} | select | evaluation
    if operation in supervised and task not in TASKS:
        raise ValueError('supervised operation requires an explicit task')
    if task is not None and task not in TASKS:
        raise ValueError('invalid task')
    if operation in fit:
        allowed = {'train'}
    elif operation in select:
        allowed = {'train', 'validation'}
    elif operation in evaluation:
        allowed = {'test'} if operation == 'internal_evaluation' else {'external'}
        if evaluation_mode not in ('inductive', 'transductive'):
            raise ValueError('evaluation must be explicitly inductive or transductive')
        if task not in TASKS:
            raise ValueError('evaluation requires an explicit task')
        if operation == 'internal_evaluation' and ids != doc['common_test'][task]:
            raise ValueError('internal evaluation cannot change the frozen common test IDs')
    else:
        raise ValueError('unknown operation')
    if operation not in evaluation and evaluation_mode is not None:
        raise ValueError('evaluation_mode is only allowed for evaluation')
    if any(by_id[rid]['split'] not in allowed for rid in ids):
        raise ValueError('operation cannot access the selected split')
    if any(by_id[rid]['phase'] != 'baseline' for rid in ids):
        raise ValueError('operation input records must be baseline; follow-up remains a separate target')
    if task is not None and any(by_id[rid]['eligibility'][task]['status'] != 'available' for rid in ids):
        raise ValueError('operation requires task-eligible inputs')
    # B compares measured distributions; mixed assay families are not one primary
    # distribution. This is not a ban on multimodal A or patient-outcome C models.
    if task == 'B' and operation in supervised and len({_modality_family(by_id[rid]['modality']) for rid in ids}) > 1:
        raise ValueError('B distribution inputs have mixed modality families')
    return {'operation': operation, 'task': task, 'record_ids': ids, 'evaluation_mode': evaluation_mode,
            'executes_model': False, 'manifest_digest': doc['digest']}
