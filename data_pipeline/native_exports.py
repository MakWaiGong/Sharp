"""Validate allowed export names BEFORE hashing any file. Never accept a mixed product."""
import re
from pathlib import PurePosixPath

from .local import check


PREPARED = 'prepared/zplatform_v1/'


def effective_fold(protocol, family):
    f = protocol['fold']
    entry = protocol['entry_id']
    if family == 'perturb':
        from .readers.perturb_contract import scope, canonical_fold
        name, _, _ = scope(protocol)
        return canonical_fold(name, f, protocol['cellot']['default_fold'])
    if family == 'representation':
        from .readers.representation_contract import fold_for
        return fold_for(entry, f)
    if family == 'annotation':
        from .readers.annotation_contract import protocol_splits, selected_fold
        if entry == 'cell_type_baron' and f is None:
            return None  # complete out-of-fold scoring only, not a four-fold reader
        return selected_fold(protocol_splits(protocol), f)
    if family == 'clinical' and protocol['task_key']:
        from .readers.clinical_contract import fixed_fold
        fixed_fold(f)
        return 0
    check(f is None, 'unexpected fold for this input')
    return None


def _representation(entry, fold, stages, names):
    from .readers.representation_contract import ADT_BATCHES, RNA_UNITS
    if entry in ('input_single_cell_platforms', 'rna_to_adt_citeseq'):
        units = ADT_BATCHES if entry == 'rna_to_adt_citeseq' else RNA_UNITS
        required = {PREPARED + u + ext for u in units for ext in ('.json', '.rna.h5')}
        allowed = required.copy()
        if entry == 'rna_to_adt_citeseq' and 'train' in stages:
            allowed.add(f'{PREPARED}training/fold_{fold}/{ADT_BATCHES[1 - fold]}.protein.h5')
        return required <= names <= allowed
    metadata = PREPARED + 'inputs/'
    units = {n[len(metadata):-5] for n in names if n.startswith(metadata) and n.endswith('.json')}
    if not units or not all(re.fullmatch(r'[\w.-]+', u, re.ASCII) for u in units):
        return False
    suffixes = ('.csv.gz', '.txt.gz', '.mtx.gz', '.features.tsv.gz', '.barcodes.tsv.gz', '.h5', '.mat', '.h5ad')
    allowed = {PREPARED + 'integration_inputs.json'} | {metadata + u + '.json' for u in units}
    return (allowed <= names <= allowed | {'files/' + u + ext for u in units for ext in suffixes}
            and all(any('files/' + u + ext in names for ext in suffixes) for u in units))


def _clinical(entry, stages, names):
    if entry in ('input_tonic_imaging', 'input_nsclc_spatial'):
        product = (r'(?:source_tables/)?feature_metadata\.csv|adata_processed\.h5ad|(?:units/)?[^/]+\.npz'
                   if entry == 'input_tonic_imaging' else r'(?:dcc/)?[^/]+\.dcc\.gz')
        return all(re.fullmatch(r'prepared/input_access_v1/(?:manifest\.json|' + product + ')', n) for n in names)
    for n in names:
        if n.startswith(PREPARED):
            leaf = n[len(PREPARED):]
            if ('/' in leaf or not leaf.endswith(('.json', '.npy', 'observations.csv', 'obs.csv'))
                    or re.search(r'target|truth|prediction|label|outcome', leaf, re.I)):
                return False
        elif entry == 'response_melanoma_tcells' and re.fullmatch(
                r'prepared/cellbags_v1/(?:cellbags_manifest\.json|gene_names\.json|P\d+(?:_cell_ids\.json|\.npy))', n):
            continue
        else:
            part = re.fullmatch(r'prepared/clinical_supervision_v1/' + entry + r'/[^/]+/(train|validation)\.csv', n)
            if not part or part[1] not in stages or entry in ('input_nsclc_geomx', 'response_melanoma_pre', 'response_deeppt'):
                return False
    return True


def check_products(protocol, family, stages, files, fold):
    entry = protocol['entry_id']
    names = set(files)
    if not names:
        return  # allowed only in explicit synthetic scorer fixtures
    if family == 'representation':
        ok = _representation(entry, fold, stages, names)
    elif family == 'clinical':
        ok = _clinical(entry, stages, names)
    elif family == 'annotation':
        from .readers.annotation_contract import protocol_splits
        splits = protocol_splits(protocol)
        if entry == 'cell_type_baron' and fold is None:
            check(stages == ['test'], 'out-of-fold review requires test-only exports')
            for number in splits:
                prefix = f'fold_{number}/'
                subset = {k[len(prefix):]: v for k, v in files.items() if k.startswith(prefix)}
                check(subset, 'missing out-of-fold export')
                check_products(protocol, family, stages, subset, number)
            check(all(n.split('/')[0] in {f'fold_{i}' for i in splits} for n in files),
                  'unexpected out-of-fold file')
            return
        check(fold in splits, 'input export requires one authorized donor fold')
        donors = sorted(sum(splits[fold].values(), []))
        allowed = set()
        for stage in stages:
            check(stage in splits[fold], 'unknown donor stage')
            prefix = 'prepared/annotation_v1/' + stage + '/'
            allowed.update([prefix + 'genes.json', prefix + 'view.json'])
            for donor in splits[fold][stage]:
                stem = prefix + f'unit_{donors.index(donor):02d}'
                allowed.update([stem + '.inputs.json', stem + '.npz'])
                if stage != 'test':
                    allowed.add(stem + '.targets.json')
        ok = names == allowed
    elif family == 'perturb':
        from .readers.perturb_contract import scope
        experiment, cfg, units = scope(protocol)
        base = PurePosixPath(PREPARED + cfg['path'])
        allowed = {str(base.with_suffix('.axes.h5ad'))}
        if experiment == 'sciplex3':
            allowed.add(PREPARED + cfg['targets_file'])
        for stage in stages:
            check(stage in ('train', 'validation', 'test'), 'unknown distribution stage')
            folder = base.with_suffix('.views') / fold.replace(':', '_') / stage
            allowed.add(str(folder / (cfg['source'] + '.h5ad')))
            if stage != 'test':
                allowed.update(str(folder / (u.split('/')[1] + '.h5ad')) for u in units)
        ok = names == allowed
    else:
        from .readers.spatial_protocol import spatial_units
        units = spatial_units(protocol)
        if entry == 'spatial_domain_dlpfc':
            allowed = {f'files/h5/{u}_filtered_feature_bc_matrix.h5' for u in units}
            allowed.update(f'files/10x/{u}/tissue_positions_list.txt' for u in units)
        else:
            allowed = {f'prepared/spatial_inputs_v1/{u}.h5' for u in units}
        ok = names <= allowed
    check(ok, 'unexpected file or supervision in native export')
