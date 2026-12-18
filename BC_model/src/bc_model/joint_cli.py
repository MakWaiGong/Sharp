"""Opt-in metadata planning and bounded joint development training.

This entrypoint never evaluates internal test or hospital data. It does not
claim the full-resource joint run is a strict same-budget native baseline
comparison. Use an explicitly matched task mode and reviewed input universe for
such a comparison. Existing training/prediction CLIs remain unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from .artifact_paths import resolve_artifact_path
import sys

from .joint_data import read_json, validate_manifest, prepare_development_data, digest, split_records
from .joint_split import propose_splits, validate_plan
from .joint_objectives import DIRECT_RESPONSE, V1_KEYS, named_rows, objective_name


def write_json(path, value):
    with resolve_artifact_path(path).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def select_run(plan, name):
    if name == 'base':
        return plan['base']
    hits = [run for run in plan['runs'] if run['run_id'] == name]
    if len(hits) != 1:
        raise ValueError('run ID must identify exactly one frozen split run')
    return hits[0]


def shared_bc_state_sha256(model):
    import torch
    checksum = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        if name.startswith(('staig_adapter.', 'weak_supervisor.')) or not isinstance(value, torch.Tensor):
            continue
        checksum.update(name.encode())
        checksum.update(str((str(value.dtype), tuple(value.shape))).encode())
        checksum.update(value.detach().cpu().contiguous().numpy().tobytes())
    return checksum.hexdigest()


def run_fit(args):
    import torch
    from .joint_model import JointBCModel
    from .joint_training import train_joint, load_joint_checkpoint, evaluate_joint
    from .joint_reporting import write_validation_report
    output = resolve_artifact_path(args.output)
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError('output must be a new directory with an existing parent')
    if args.device != 'cpu':
        raise ValueError('initial bounded joint development entry supports explicit cpu only')
    if getattr(args, 'weak_c', False) and args.staig_panel is not None:
        raise ValueError('weak response does not yet support STAIG context; run a separate comparison')
    if getattr(args, 'weak_c', False) and args.task_mode != V1_KEYS[DIRECT_RESPONSE]:
        raise ValueError('weak response requires --objective direct_response for baseline-only data projection')
    objective = 'joint' if args.task_mode == 'joint' else objective_name(args.task_mode)
    manifest = read_json(args.manifest)
    validate_manifest(manifest)
    if any(row.get('modality') == 'probe' for row in manifest['observations']) and not getattr(args, 'probe_encoder', False):
        raise ValueError('probe observations require explicit --probe-encoder')
    plan = read_json(args.split_plan)
    validate_plan(split_records(manifest), plan)
    selected = select_run(plan, args.run)
    prepared = prepare_development_data(manifest, selected['assignments'], task_mode=args.task_mode,
                                        max_units=args.max_units, max_features=args.max_features)
    bindings = {**prepared['bindings'], 'split_plan_sha256': plan['plan_sha256'],
                'split_run_id': selected['run_id'], 'seed': args.seed,
                'selection_policy': 'fixed_epochs',
                'notices': ['RESEARCH DEVELOPMENT ONLY; NOT CLINICAL',
                    'Full-resource joint development is not a same-data-budget native baseline comparison',
                    'No internal test or hospital payload is consumed by this trainer']}
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    adapter = None
    staig_panel = None
    if args.staig_panel is not None:
        from .joint_staig import JointSTAIGAdapter
        staig_panel = read_json(args.staig_panel)
        feature_names = staig_panel.get('feature_keys')
        if not isinstance(feature_names, list) or not set(feature_names) <= set(prepared['registry'].keys):
            raise ValueError('STAIG panel must be contained in the same frozen BC training feature vocabulary')
        adapter = JointSTAIGAdapter(feature_names, prepared['bindings']['preprocessing_sha256'],
            prepared['config'].d_model, n_neighbors=args.staig_neighbors,
            net_config={'in_dim': len(feature_names), 'hidden_dim': args.staig_hidden_dim,
                        'proj_dim': args.staig_hidden_dim, 'n_layers': 1, 'activation': 'prelu'})
        # Constructing the extra native net must not alter the shared BC initialization.
        torch.manual_seed(args.seed)
    if getattr(args, 'weak_c', False):
        from .weak_joint_model import WeakJointBCModel
        endpoint_keys = sorted({(e['source_id'], e['endpoint_name']) for e in prepared['train_data']['endpoints']})
        if not endpoint_keys:
            raise ValueError('weak response requires at least one declared training source/endpoint')
        model = WeakJointBCModel(prepared['config'], prepared['registry'],
            condition_names=prepared['condition_names'], response_endpoint_names=prepared['endpoint_names'],
            endpoint_keys=endpoint_keys, max_blocks=getattr(args, 'weak_max_blocks', 8), seed=args.seed,
            probe_encoder=getattr(args, 'probe_encoder', False), staig_adapter=adapter)
    else:
        model_type = JointBCModel
        if getattr(args, 'probe_encoder', False):
            from .probe_model import ProbeJointBCModel
            model_type = ProbeJointBCModel
        model = model_type(prepared['config'], prepared['registry'],
            condition_names=prepared['condition_names'], response_endpoint_names=prepared['endpoint_names'],
            staig_adapter=adapter)
    initial_shared_sha = shared_bc_state_sha256(model)
    bindings['shared_bc_initial_state_sha256'] = initial_shared_sha
    bindings['staig_fusion_request'] = {'enabled': adapter is not None,
        'panel_sha256': None if staig_panel is None else digest(staig_panel),
        'pretrain_steps': 0 if adapter is None else args.staig_pretrain_steps,
        'pretrain_lr': None if adapter is None else args.staig_pretrain_lr,
        'scope': 'train-only RNA with real coordinates and a complete observed common panel',
        'downstream_encoder': 'frozen' if adapter is not None else 'not_applicable',
        'resource_note': 'Native encoder pretraining is additional declared computation, not hidden extra data.'}
    output.mkdir(exist_ok=False)
    write_json(output / 'development_manifest.json', prepared['development_manifest'])
    write_json(output / 'preprocessing.json', prepared['preprocessing'])
    write_json(output / 'data_access_ledger.json', prepared['access_ledger'])
    prepared['registry'].save(output / 'feature_registry.json')
    write_json(output / 'run_selection.json', {'run_id': selected['run_id'],
        'anchor_cluster': selected.get('anchor_cluster'), 'counts': selected['counts'],
        'validation_mode': selected['validation_mode'], 'warnings': selected['warnings'],
        'split_plan_sha256': plan['plan_sha256'], 'task_mode': objective})
    label_ledger = []
    for split in ('train', 'validation'):
        for endpoint in prepared[split + '_data']['endpoints']:
            label_ledger.append({'split': split, 'endpoint_key': endpoint['endpoint_key'],
                'patient_key': endpoint['patient_key'], 'source_id': endpoint['source_id'],
                'endpoint_name': endpoint['endpoint_name'], 'baseline_record_ids': endpoint['baseline_ids'],
                'label_evidence': endpoint['label_evidence']})
    write_json(output / 'label_access_ledger.json', label_ledger)
    staig_pretraining = None
    if adapter is not None:
        from .joint_staig import fit_joint_staig
        staig_pretraining = fit_joint_staig(model, prepared['train_data'],
            steps=args.staig_pretrain_steps, seed=args.seed, lr=args.staig_pretrain_lr)
        if shared_bc_state_sha256(model) != initial_shared_sha:
            raise RuntimeError('STAIG pretraining unexpectedly changed shared BC parameters')
        write_json(output / 'staig_pretraining.json', staig_pretraining)
        write_json(output / 'staig_panel.json', staig_panel)
    write_json(output / 'initialization.json', {'shared_bc_state_sha256': initial_shared_sha,
        'staig_pretraining_did_not_change_bc': adapter is None or shared_bc_state_sha256(model) == initial_shared_sha})
    result = train_joint(model, prepared['train_data'], validation_data=prepared['validation_data'],
        output_dir=output / 'training', epochs=args.epochs, max_optimizer_steps=args.max_steps,
        lr=args.learning_rate, seed=args.seed, task_mode=args.task_mode,
        task_weights={key: getattr(args, 'weight_' + name) for name, key in V1_KEYS.items()},
        device='cpu', bindings=bindings, selection_policy='fixed_epochs')
    validation = result['validation']
    source_ids = sorted({row['source_id'] for row in manifest['observations']
                         if row['source_role'] == 'public'})
    for source in manifest.get('source_coverage', []):
        sid = source.get('source_id')
        if isinstance(sid, str) and 'hospital' not in sid.casefold() and sid not in source_ids:
            source_ids.append(sid)
    omissions = named_rows(prepared['validation_data']['unavailable'] + validation.get('unavailable', []))
    report = write_validation_report(output / 'validation_report', validation['rows'],
        examples=validation.get('examples', []), source_ids=sorted(source_ids),
        context={'bindings': {**bindings, 'task_mode': objective}, 'unavailable': omissions,
                 'endpoint_names': prepared['endpoint_names'],
                 'condition_names': prepared['condition_names'],
                 'parameter_selection': 'fixed budget; validation reported but not used for adaptive search',
                 'domain_labels': 'latent research slots, not validated pathology classes',
                 'post_prediction': 'expression/state anchored to baseline positions; patient-level unpaired distributions',
                 'unsupported': ['unsupervised clinical endpoints', 'untrained cell composition or named region states',
                                 'expression uncertainty without uncertainty supervision',
                                 'physical cell migration/new tissue geometry', 'clinical best-drug recommendations']})
    write_json(output / 'unavailable.json', omissions)
    # Only trust the checkpoint created in this process, never arbitrary inputs.
    reloaded, metadata = load_joint_checkpoint(result['checkpoint'], trust_checkpoint=True,
        registry=prepared['registry'], condition_names=prepared['condition_names'],
        response_endpoint_names=prepared['endpoint_names'], device='cpu')
    repeated = evaluate_joint(reloaded, prepared['validation_data'], coverage=metadata['coverage'],
                              seed=args.seed, task_mode=args.task_mode)
    if digest(repeated) != digest(validation):
        raise RuntimeError('checkpoint reload did not reproduce the frozen validation result')
    summary = {'status': ('development_training_completed' if result['actual_optimizer_steps'] > 0
                          else 'unavailable_no_eligible_supervision'), 'output': str(output),
        'task_source_exposures': {objective_name(k): v for k, v in result.get('task_source_exposures', {}).items()},
        'training_unavailable': named_rows(result.get('training_unavailable', [])),
        'actual_optimizer_steps': result['actual_optimizer_steps'], 'task_mode': objective,
        'shared_bc_initial_state_sha256': initial_shared_sha,
        'staig_enabled': adapter is not None,
        'staig_pretrain_successful_steps': 0 if staig_pretraining is None else staig_pretraining['pretraining']['successful_steps'],
        'staig_pretrain_source_exposures': {} if staig_pretraining is None else staig_pretraining['pretraining'].get('source_exposures', {}),
        'staig_projection_consumed_steps': 0 if adapter is None else adapter.projection_consumed_steps,
        'staig_validation_eligibility_counts': {status: sum(row['status'] == status for row in validation.get('staig_fusion', {}).get('observations', []))
                                               for status in ('fused', 'not_fused')},
        'fusion_scope_notice': 'First native fusion pilot uses multi-source Visium RNA; no held-out-platform performance claim.',
        'checkpoint': result['checkpoint'], 'checkpoint_validation_reproduced': True,
        'train_observations': len(prepared['train_data']['observations']),
        'validation_observations': len(prepared['validation_data']['observations']),
        'train_sources': sorted({o['source_id'] for o in prepared['train_data']['observations']}),
        'validation_sources': sorted({o['source_id'] for o in prepared['validation_data']['observations']}),
        'train_distribution_groups': len(prepared['train_data']['distributions']),
        'train_clinical_endpoints': len(prepared['train_data']['endpoints']),
        'endpoint_names': prepared['endpoint_names'],
        'withheld_records_not_opened_by_loader': prepared['development_manifest']['withheld_record_count'],
        'validation_rows': len(validation['rows']), 'figure_counts': report.get('figure_counts'),
        'notices': bindings['notices']}
    write_json(output / 'summary.json', summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description='Engineering objectives only; see bc-tasks for research definitions. No internal test or hospital evaluation.')
    sub = parser.add_subparsers(dest='command', required=True)
    plan = sub.add_parser('plan', help='metadata-only deterministic patient/source split plans')
    plan.add_argument('--manifest', required=True)
    plan.add_argument('--output', required=True)
    plan.add_argument('--seed', type=int, default=20261208)
    plan.add_argument('--large-min', type=int, default=20)
    fit = sub.add_parser('fit', help='bounded train/validation-only joint development')
    fit.add_argument('--manifest', required=True)
    fit.add_argument('--split-plan', required=True)
    fit.add_argument('--run', default='base')
    fit.add_argument('--output', required=True)
    modes = fit.add_mutually_exclusive_group()
    modes.add_argument('--objective', choices=['joint', *V1_KEYS], default='joint',
                       help='existing trainer objectives, not longitudinal spatial validation')
    modes.add_argument('--task-mode', choices=['joint', *V1_KEYS.values()], help=argparse.SUPPRESS)
    fit.add_argument('--epochs', type=int, default=1)
    fit.add_argument('--max-steps', type=int, default=24)
    fit.add_argument('--max-units', type=int, default=128)
    fit.add_argument('--max-features', type=int, default=128)
    fit.add_argument('--learning-rate', type=float, default=0.001)
    for name, key in V1_KEYS.items():
        weights = fit.add_mutually_exclusive_group()
        weights.add_argument('--weight-' + name.replace('_', '-'), type=float, default=1.0)
        weights.add_argument('--weight-' + key.lower(), dest='weight_' + name, type=float, help=argparse.SUPPRESS)
    fit.add_argument('--seed', type=int, default=20261208)
    fit.add_argument('--device', choices=['cpu'], default='cpu')
    fit.add_argument('--weak-response', action='store_true', dest='weak_c', help='patient-bag response heads; baseline-only, no STAIG context')
    fit.add_argument('--weak-c', action='store_true', help=argparse.SUPPRESS)
    fit.add_argument('--weak-max-blocks', type=int, default=8, help='predeclared maximum baseline blocks per patient')
    fit.add_argument('--probe-encoder', action='store_true', help='explicitly enable independent PROBE encoder; new probe weights are untrained')
    fit.add_argument('--staig-panel', help='explicit shared RNA panel JSON; omission retains BC-only')
    fit.add_argument('--staig-pretrain-steps', type=int, default=8)
    fit.add_argument('--staig-pretrain-lr', type=float, default=0.001)
    fit.add_argument('--staig-hidden-dim', type=int, default=64)
    fit.add_argument('--staig-neighbors', type=int, default=5)
    args = parser.parse_args(argv)
    try:
        if args.command == 'plan':
            manifest = read_json(args.manifest)
            validate_manifest(manifest)
            result = propose_splits(split_records(manifest), seed=args.seed, large_min=args.large_min)
            write_json(args.output, result)
            answer = {'output': str(args.output), 'plan_sha256': result['plan_sha256'],
                      'base_counts': result['base']['counts'], 'cv_runs': len(result['runs']),
                      'warnings': result['warnings']}
        else:
            if args.task_mode is None:
                args.task_mode = V1_KEYS.get(args.objective, args.objective)
            answer = run_fit(args)
        print(json.dumps(answer, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (ValueError, TypeError, OSError, KeyError, RuntimeError, AssertionError) as exc:
        print('joint_cli: ' + type(exc).__name__ + ': ' + str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
