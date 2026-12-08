"""Conservative source-local identities and append-only public PROBE correction.

No canonical merge, aggregation, filtering, statistics fitting or training occurs.
Reference declarations are not independently verified snapshots.  This module
intentionally does not accept a caller's ``snapshot-verified`` assertion.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from .artifact_paths import resolve_artifact_path
import re
from urllib.parse import quote, unquote
import zipfile

import numpy as np

HNSCC_SOURCE = 'HNSCC_GEOMX_GSE226134'
NAMESPACES = frozenset({'RNA', 'PROTEIN', 'PROBE'})
EXACT_STATUSES = frozenset({'exact_approved_symbol', 'ensembl_id_direct'})
_SHA = re.compile(r'[0-9a-f]{64}\Z')
_ENSG = re.compile(r'ENSG[0-9]+(?:\.[0-9]+)?\Z')
_RTS = re.compile(r'RTS[0-9]+\Z')


def file_sha256(path):
    h = hashlib.sha256()
    with resolve_artifact_path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def parse_source_key(key):
    """Decode exactly once; '+' is literal, and encoded delimiters remain raw IDs."""
    if not isinstance(key, str):
        raise ValueError('feature key must be text')
    parts = key.split(':', 2)
    if len(parts) != 3:
        raise ValueError('expected NAMESPACE:source_id:percent_encoded_raw_id')
    namespace, source, encoded = parts
    if namespace not in NAMESPACES or not source or source != source.strip():
        raise ValueError('invalid feature namespace/source')
    if any(ord(c) < 32 for c in source):
        raise ValueError('source contains control characters')
    raw = unquote(encoded, errors='strict')
    if not raw or quote(raw, safe='') != encoded:
        raise ValueError('noncanonical or invalid percent encoding')
    return namespace, source, raw


def validate_source_key(key, *, expected_namespace=None, expected_source=None, feature_type=None):
    namespace, source, raw = parse_source_key(key)
    if expected_namespace is not None and namespace != expected_namespace:
        raise ValueError('feature namespace differs from declared assay feature type')
    if expected_source is not None and source != expected_source:
        raise ValueError('source-local key belongs to another source')
    if _RTS.fullmatch(raw) and namespace != 'PROBE':
        raise ValueError('RTS identifier requires PROBE namespace, never RNA')
    if feature_type in {'protein_marker', 'marker_channel', 'antibody'} and namespace != 'PROTEIN':
        raise ValueError('protein marker cannot be an RNA gene')
    if feature_type in {'probe_code', 'GeoMx_target_probe', 'RNA_probe'} and namespace != 'PROBE':
        raise ValueError('probe feature requires PROBE namespace')
    return namespace, source, raw


def _candidates(evidence, field):
    values = evidence.get(field, [])
    if not isinstance(values, list) or any(not isinstance(v, str) or not v or v != v.strip() for v in values):
        raise ValueError(field + ' must be an explicit list of nonempty IDs')
    return sorted(set(values))


def identity_decision(evidence):
    """Pure, fail-closed identity diagnostic; never authorizes a canonical merge.

    Required: source_key, source_scope, raw_id. Candidate arrays describe ALL
    original targets, not merely candidates surviving a reference-table join.
    Only absent/reference-declared evidence is supported in this version.
    """
    if not isinstance(evidence, dict):
        raise ValueError('identity evidence must be a dictionary')
    namespace, source, raw = validate_source_key(
        evidence.get('source_key'), feature_type=evidence.get('feature_type'))
    if evidence.get('raw_id') != raw:
        raise ValueError('decoded key and raw_id disagree')
    scope = evidence.get('source_scope')
    if not isinstance(scope, str) or not scope.strip():
        raise ValueError('matrix-specific source_scope is required')
    reference = evidence.get('reference') or {'mode': 'none'}
    if not isinstance(reference, dict) or reference.get('mode') not in {'none', 'reference-declared'}:
        raise ValueError('independent snapshot verification is not implemented; do not claim verified')
    if reference.get('verified') or reference.get('snapshot_verified'):
        raise ValueError('reference declaration cannot claim verified')
    declared = reference['mode'] == 'reference-declared'
    if declared and (not _SHA.fullmatch(str(reference.get('sha256', ''))) or not reference.get('provenance')):
        raise ValueError('reference-declared requires a SHA256 and provenance citation')
    raw_targets = _candidates(evidence, 'raw_target_candidates')
    hgnc = _candidates(evidence, 'hgnc_candidates')
    ensembl = _candidates(evidence, 'ensembl_candidates')
    status = evidence.get('mapping_status')
    reasons = []
    if namespace != 'RNA':
        reasons.append('non_RNA_namespace_not_gene_equivalent')
    if len(raw_targets) != 1:
        reasons.append('original_target_cardinality_not_one')
    if len(hgnc) != 1 or len(ensembl) != 1:
        reasons.append('canonical_target_cardinality_not_one')
    if status not in EXACT_STATUSES:
        reasons.append('mapping_status_not_exact')
    id_concordant = True
    if _ENSG.fullmatch(raw):
        # No silent version stripping or symbol fallback may replace a raw ID.
        id_concordant = ensembl == [raw]
        if not id_concordant:
            reasons.append('raw_ensembl_and_symbol_mapping_conflict_or_version_unproven')
    if '|' in str(evidence.get('raw_name', '')) or '|' in str(evidence.get('hgnc_symbol', '')):
        reasons.append('composite_symbol_not_unique')
    candidate = namespace == 'RNA' and not reasons
    reasons.append('reference_snapshot_not_independently_verified' if declared else 'reference_evidence_absent')
    return {
        'schema_version': 'bc_joint_feature_identity_v1',
        'source_key': evidence['source_key'], 'source_id': source,
        'source_scope': scope, 'namespace': namespace, 'raw_id': raw,
        'mapping_status': status, 'raw_target_candidates': raw_targets,
        'hgnc_candidates': hgnc, 'ensembl_candidates': ensembl,
        'id_name_concordant': id_concordant,
        'exact_unique_candidate': candidate,
        'reference_mode': reference['mode'], 'reference': deepcopy(reference), 'reference_verified': False,
        'merge_allowed': False, 'canonical_key': None,
        'reject_reasons': reasons,
    }


def validate_identity_decision(decision):
    """Reject unsupported upgrade of a diagnostic into a verified merge claim."""
    if not isinstance(decision, dict) or decision.get('schema_version') != 'bc_joint_feature_identity_v1':
        raise ValueError('unsupported identity decision')
    namespace, source, raw = validate_source_key(decision.get('source_key'))
    if (decision.get('namespace'), decision.get('source_id'), decision.get('raw_id')) != (namespace, source, raw):
        raise ValueError('identity/key mismatch')
    if decision.get('merge_allowed') is not False or decision.get('reference_verified') is not False or decision.get('canonical_key') is not None:
        raise ValueError('this version cannot authorize canonical merges or verified references')
    if decision.get('reference_mode') not in {'none', 'reference-declared'}:
        raise ValueError('unsupported reference verification claim')
    if not decision.get('reject_reasons'):
        raise ValueError('a blocked identity needs explicit reasons')
    return True


def corrected_probe_keys(keys, *, source=HNSCC_SOURCE):
    if not isinstance(keys, np.ndarray) or keys.ndim != 1 or keys.dtype.kind not in 'US':
        raise ValueError('feature_keys must be a one-dimensional string array')
    values = keys.astype(str).tolist()
    if not values or len(values) != len(set(values)):
        raise ValueError('empty or duplicate source keys')
    result = []
    for key in values:
        namespace, got_source, raw = parse_source_key(key)
        if namespace != 'RNA' or got_source != source or not _RTS.fullmatch(raw):
            raise ValueError('correction only accepts original RNA:HNSCC:RTS keys')
        result.append('PROBE:' + source + ':' + quote(raw, safe=''))
    return np.asarray(result, dtype=str)


def assert_namespace_only_arrays(original, corrected):
    """Check every array, including labels/masks/embedded metadata, bit-for-bit."""
    if set(original) != set(corrected) or 'feature_keys' not in original:
        raise ValueError('NPZ array inventory changed')
    expected = corrected_probe_keys(original['feature_keys'])
    if not np.array_equal(expected, corrected['feature_keys']):
        raise ValueError('feature_keys changed beyond the authorized prefix')
    for name in original:
        if name == 'feature_keys':
            continue
        a, b = original[name], corrected[name]
        if a.dtype != b.dtype or a.shape != b.shape or a.tobytes(order='C') != b.tobytes(order='C'):
            raise ValueError('non-feature array changed: ' + name)
    return True


def _load_npz(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or any(not n.endswith('.npy') or '/' in n for n in names):
            raise ValueError('unexpected or duplicate NPZ members')
    with np.load(path, allow_pickle=False) as z:
        return {name: z[name] for name in z.files}


def assert_namespace_only_manifest(original, corrected):
    """All identity, phase, label, B/C, order and unrelated metadata stay exact."""
    old, new = deepcopy(original), deepcopy(corrected)
    new.pop('namespace_correction', None)
    if len(old['observations']) != len(new['observations']):
        raise ValueError('record count changed')
    for a, b in zip(old['observations'], new['observations']):
        if a['source_id'] == HNSCC_SOURCE:
            if b.get('feature_namespace') != 'PROBE':
                raise ValueError('corrected HNSCC requires PROBE feature namespace')
            b.pop('feature_namespace', None)
            for field in ('path', 'file_sha256'):
                b[field] = a[field]
            prov = b.get('provenance', {})
            if prov.get('feature_namespace') != 'PROBE':
                raise ValueError('corrected provenance must declare PROBE')
            prov.pop('namespace_correction', None)
            if 'feature_namespace' in a.get('provenance', {}):
                prov['feature_namespace'] = a['provenance']['feature_namespace']
            else:
                prov.pop('feature_namespace', None)
        if a != b:
            raise ValueError('record identity/roles/phase/labels/provenance changed beyond namespace: ' + a['record_id'])
    if len(old.get('source_coverage', [])) != len(new.get('source_coverage', [])):
        raise ValueError('source coverage count changed')
    for a, b in zip(old.get('source_coverage', []), new.get('source_coverage', [])):
        if a['source_id'] == HNSCC_SOURCE:
            for key in ('feature_namespace', 'feature_semantics', 'gene_program_eligible', 'feature_mapping_note'):
                if key in a:
                    b[key] = a[key]
                else:
                    b.pop(key, None)
        if a != b:
            raise ValueError('source coverage identity or counts changed')
    if old != new:
        raise ValueError('manifest tasks, labels, B/C groups or preparation metadata changed')
    return True


def assert_same_assignments(original_plan, corrected_plan, *, expected_runs=None):
    if original_plan['base_assignments'] != corrected_plan['base_assignments'] or original_plan['base']['assignments'] != corrected_plan['base']['assignments']:
        raise ValueError('STOP: base split assignments changed')
    old = {run['run_id']: run['assignments'] for run in original_plan['runs']}
    new = {run['run_id']: run['assignments'] for run in corrected_plan['runs']}
    if len(old) != len(original_plan['runs']) or len(new) != len(corrected_plan['runs']) or old != new:
        raise ValueError('STOP: split run identities/assignments changed')
    if expected_runs is not None and len(new) != expected_runs:
        raise ValueError('unexpected split run count')
    if original_plan['groups'] != corrected_plan['groups'] or original_plan['clusters'] != corrected_plan['clusters']:
        raise ValueError('STOP: patient/isolation grouping changed')
    return True


def _json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')


def _exclusive_bytes(path, payload):
    with resolve_artifact_path(path).open('xb') as f:
        f.write(payload)


def correct_hnscc_namespace(manifest_path, original_plan_path, *, output_plan_path,
                            expected_records=96, expected_runs=17):
    """Append-only public static conversion; refuses ALL pre-existing targets.

    Verify old payload hashes first; preflight a metadata-only split proposal.
    Write only namespace_probe_v2/, full_manifest_probe_v2.json,
    namespace_probe_v2_audit.json, and the explicitly provided new split plan.
    A failure may leave new partial artifacts; they are never silently replaced.
    No old model/registry is migrated.  Embedded NPZ metadata is left byte-exact.
    """
    from .joint_data import read_json, split_records, validate_manifest
    from .joint_split import propose_splits, validate_plan

    manifest_path, original_plan_path = resolve_artifact_path(manifest_path).resolve(), resolve_artifact_path(original_plan_path).resolve()
    plan_path = resolve_artifact_path(output_plan_path).resolve()
    original = read_json(manifest_path)
    validate_manifest(original)
    root = resolve_artifact_path(original['data_root']).resolve()
    if root != manifest_path.parent:
        raise ValueError('manifest must reside within its declared data_root')
    directory = root / 'namespace_probe_v2'
    manifest_out = root / 'full_manifest_probe_v2.json'
    audit_out = root / 'namespace_probe_v2_audit.json'
    targets = [directory, manifest_out, audit_out, plan_path]
    if len(set(targets)) != 4 or plan_path in {manifest_path, original_plan_path}:
        raise ValueError('output paths must be distinct and new')
    if any(p.exists() or p.is_symlink() for p in targets):
        raise FileExistsError('STOP: append-only target already exists')
    if not plan_path.parent.is_dir():
        raise ValueError('new plan parent must already exist')
    old_manifest_sha, old_plan_sha = file_sha256(manifest_path), file_sha256(original_plan_path)
    plan = read_json(original_plan_path)
    if plan.get('seed') != 20261208 or plan.get('large_min') != 20:
        raise ValueError('unexpected original split seed/large_min')
    validate_plan(split_records(original), plan)
    selected = [row for row in original['observations'] if row['source_id'] == HNSCC_SOURCE]
    if len(selected) != expected_records or len(plan['runs']) != expected_runs:
        raise ValueError('unexpected HNSCC record or split run count')
    source_paths = {}
    for row in original['observations']:
        if row['source_role'] != 'public' or 'hospital' in (row['source_id'] + '/' + row['path']).lower():
            raise ValueError('namespace correction may read public static payloads only')
        rel = Path(row['path'])
        path = root / rel
        if rel.is_absolute() or '..' in rel.parts or path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError('unsafe payload path')
        if file_sha256(path) != row['file_sha256']:
            raise ValueError('old payload SHA256 mismatch: ' + row['record_id'])
        source_paths[row['record_id']] = path
    # Check payload schemas/keys before any writes, without fitting/selection.
    for row in selected:
        corrected_probe_keys(_load_npz(source_paths[row['record_id']])['feature_keys'])
    corrected = deepcopy(original)
    correction = {
        'schema_version': 'bc_namespace_probe_correction_v2',
        'operation': 'RNA_to_PROBE_prefix_only', 'source_id': HNSCC_SOURCE,
        'original_manifest': str(manifest_path), 'original_manifest_sha256': old_manifest_sha,
        'record_count': len(selected), 'canonical_merge': False,
        'aggregation': False, 'filtering': False, 'parameter_fit': False,
        'training': False, 'old_model_weight_migration': False,
        'reference_mode': 'reference-declared', 'reference_verified': False,
        'semantics': 'probe-level only; controls and multi-target values retained; not an RNA gene program',
        'array_metadata_policy': 'all embedded NPZ arrays except feature_keys are preserved bit-for-bit',
    }
    corrected['namespace_correction'] = correction
    destinations = set()
    for row in corrected['observations']:
        if row['source_id'] != HNSCC_SOURCE:
            continue
        old_path, old_sha = row['path'], row['file_sha256']
        name = hashlib.sha256(row['record_id'].encode('utf-8')).hexdigest()[:24] + '.npz'
        row['path'] = 'namespace_probe_v2/' + name
        if row['path'] in destinations:
            raise ValueError('new payload filename collision')
        destinations.add(row['path'])
        row['feature_namespace'] = 'PROBE'
        prov = row.setdefault('provenance', {})
        previous = prov.get('feature_namespace')
        prov['feature_namespace'] = 'PROBE'
        prov['namespace_correction'] = {
            'operation': 'RNA_to_PROBE_prefix_only', 'previous_path': old_path,
            'previous_file_sha256': old_sha, 'previous_feature_namespace': previous,
            'feature_type': 'PROBE', 'canonical_merge': False,
            'gene_program_eligible': False, 'reference_verified': False,
        }
    for coverage in corrected.get('source_coverage', []):
        if coverage['source_id'] == HNSCC_SOURCE:
            coverage.update(feature_namespace='PROBE', feature_semantics='GeoMx RTS probe-level, not RNA gene identity',
                            gene_program_eligible=False,
                            feature_mapping_note='Prefix-only correction. Controls and multi-target probes retained unchanged; PKC target annotations do not authorize canonical merging.')
    assert_namespace_only_manifest(original, corrected)
    proposed = propose_splits(split_records(corrected), seed=20261208, large_min=20)
    assert_same_assignments(plan, proposed, expected_runs=expected_runs)
    # Reserve this conversion's exclusive namespace only after all preflight checks.
    directory.mkdir(exist_ok=False)
    entries = []
    original_by_id = {row['record_id']: row for row in original['observations']}
    for row in corrected['observations']:
        if row['source_id'] != HNSCC_SOURCE:
            continue
        old = original_by_id[row['record_id']]
        path = source_paths[row['record_id']]
        if file_sha256(path) != old['file_sha256']:
            raise ValueError('old payload changed after preflight')
        arrays = _load_npz(path)
        rewritten = dict(arrays, feature_keys=corrected_probe_keys(arrays['feature_keys']))
        out = root / row['path']
        with out.open('xb') as f:
            np.savez_compressed(f, **rewritten)
        assert_namespace_only_arrays(arrays, _load_npz(out))
        row['file_sha256'] = file_sha256(out)
        entries.append({'record_id': row['record_id'], 'old_path': old['path'],
                        'old_sha256': old['file_sha256'], 'new_path': row['path'],
                        'new_sha256': row['file_sha256'], 'feature_count': len(rewritten['feature_keys']),
                        'all_other_arrays_bitwise_equal': True,
                        'array_names': sorted(arrays)})
    for row in original['observations']:
        if file_sha256(source_paths[row['record_id']]) != row['file_sha256']:
            raise ValueError('old payload changed during conversion')
    if file_sha256(manifest_path) != old_manifest_sha or file_sha256(original_plan_path) != old_plan_sha:
        raise ValueError('old manifest or split plan changed during conversion')
    validate_manifest(corrected)
    assert_namespace_only_manifest(original, corrected)
    final_plan = propose_splits(split_records(corrected), seed=20261208, large_min=20)
    assert_same_assignments(plan, final_plan, expected_runs=expected_runs)
    validate_plan(split_records(corrected), final_plan)
    manifest_bytes, plan_bytes = _json_bytes(corrected), _json_bytes(final_plan)
    audit = {
        **correction, 'schema_version': 'bc_namespace_probe_audit_v2',
        'all_public_payload_sha256_verified': len(original['observations']),
        'original_manifest_sha256': old_manifest_sha, 'original_plan_file_sha256': old_plan_sha,
        'new_manifest': str(manifest_out), 'new_manifest_file_sha256': hashlib.sha256(manifest_bytes).hexdigest(),
        'new_split_plan': str(plan_path), 'new_plan_file_sha256': hashlib.sha256(plan_bytes).hexdigest(),
        'original_plan_sha256': plan['plan_sha256'], 'new_plan_sha256': final_plan['plan_sha256'],
        'base_assignments_unchanged': True, 'all_run_assignments_unchanged': True,
        'split_run_count': len(final_plan['runs']), 'roles_identity_phase_labels_B_C_unchanged': True,
        'entries': entries,
    }
    # Manifest is the last publication marker. Partial outputs are never retried over.
    _exclusive_bytes(audit_out, _json_bytes(audit))
    _exclusive_bytes(plan_path, plan_bytes)
    _exclusive_bytes(manifest_out, manifest_bytes)
    return {'manifest': str(manifest_out), 'audit': str(audit_out), 'split_plan': str(plan_path),
            'records_corrected': len(entries), 'features_corrected': sum(x['feature_count'] for x in entries),
            'split_runs_unchanged': len(final_plan['runs']), 'new_plan_sha256': final_plan['plan_sha256']}
