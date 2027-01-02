"""Pure checks shared by the annotation view reader and the offline scorer."""
from data_pipeline.local import check, numeric


BARON = 'cell_type_baron'
XIN = 'cell_type_xin'
SEGERSTOLPE = 'cell_type_segerstolpe'
BARON_CELLS = {'human1': 1937, 'human2': 1724, 'human3': 3605, 'human4': 1303}
ROLES = ('train', 'validation', 'test')
_IDENTITY = {
    BARON: ('baron_GSE84133', 'T1e_cell_type_annotation_baron_v0.2'),
    XIN: ('xin_GSE81608', 'T1e_cell_type_annotation_xin_v1'),
    SEGERSTOLPE: ('segerstolpe_E-MTAB-5061', 'T1e_cell_type_annotation_segerstolpe_v1'),
}
_MISSING = {'nan', 'none', 'null', 'inf', '+inf', '-inf', 'infinity', '+infinity', '-infinity'}


def identifiers(values):
    check(isinstance(values, list) and values and all(
        isinstance(x, str) and x and x.strip() == x and x.isprintable() for x in values
    ) and len(values) == len(set(values)), 'expected unique, nonempty identifiers')
    return values


def valid_label(value, *, prediction=False):
    # A finite numeric prediction is a distinct category, never a vocabulary index.
    if prediction and numeric(value):
        return True
    return (isinstance(value, str) and value.isprintable() and bool(value.strip())
            and value.strip().lower() not in _MISSING)


def _members(entry):
    """Frozen membership guards, not a split generator or fallback for missing specs."""
    if entry == BARON:
        donors = list(BARON_CELLS)
        for i, test in enumerate(donors):
            val = donors[(i + 1) % 4]
            yield [d for d in donors if d not in (test, val)], [val], [test]
    elif entry == XIN:
        yield ([f'Non T2D {i}' for i in range(1, 9)] + [f'T2D {i}' for i in range(1, 5)],
               ['Non T2D 9', 'Non T2D 10', 'T2D 5'], ['Non T2D 11', 'Non T2D 12', 'T2D 6'])
    else:
        yield ['H1', 'H2', 'H3', 'H4', 'T2D1', 'T2D2'], ['H5', 'T2D3'], ['H6', 'T2D4']


def protocol_splits(protocol):
    """Check every fold (including those not requested), then copy the declared roles."""
    check(isinstance(protocol, dict), 'annotation protocol required')
    entry = protocol.get('entry_id')
    check(isinstance(entry, str) and entry in _IDENTITY
          and (protocol.get('dataset_id'), protocol.get('protocol_id')) == _IDENTITY[entry]
          and protocol.get('task_id') == 'T1e_cell_type_annotation'
          and protocol.get('task_key') == 'cell_type_annotation', 'wrong annotation protocol')
    spec, metrics, labels = (protocol.get(k) for k in ('split', 'metrics', 'labels'))
    check(isinstance(metrics, dict) and metrics.get('primary') == 'accuracy'
          and metrics.get('secondary') == 'macro_f1', 'incompatible annotation metrics')
    check(isinstance(labels, dict) and labels.get('role') == 'evaluation_only'
          and labels.get('used_as_model_input') is False and labels.get('oracle_k') is False,
          'annotation labels cannot be model features')
    for role, flag in [('train', 'allowed_for_training'), ('validation', 'allowed_for_model_selection')]:
        grant = labels.get(role + '_labels')
        check(isinstance(grant, dict) and grant.get('available') is True and grant.get(flag) is True,
              'incompatible supervision policy')
    budget = protocol.get('model_input')
    allowed = (['gene_expression', 'cell_id', 'donor_id'] if entry == BARON
               else ['expression', 'gene_names', 'cell_ids', 'unit_id'])
    check(isinstance(budget, dict) and budget.get('allowed') == allowed
          and budget.get('reference_labels_included', False) is False, 'changed annotation input budget')
    expected = list(_members(entry))
    check(isinstance(spec, dict) and spec.get('split_unit') == 'donor'
          and spec.get('uses_train_val_test') is True and spec.get('applicable') is True
          and type(spec.get('n_folds')) is int and spec['n_folds'] == len(expected),
          'expected the frozen donor split')
    if entry == BARON:
        data = protocol.get('data')
        check(isinstance(data, dict) and data.get('donors') == list(BARON_CELLS)
              and data.get('cells_per_donor') == BARON_CELLS and data.get('n_cells_total') == 8569,
              'wrong Baron population')
        check('test_labels' not in labels, 'unexpected Baron test label policy')
        rows = spec.get('folds')
        check(isinstance(rows, list) and len(rows) == 4, 'all four Baron folds required')
    else:
        test = labels.get('test_labels')
        data = protocol.get('data')
        check(isinstance(data, dict) and data.get('source_scale') == 'RPKM'
              and data.get('stored_dtype') == 'float32', 'wrong fixed-holdout expression scale')
        check(isinstance(test, dict) and test.get('allowed_for_training') is False
              and 'folds' not in spec and type(spec.get('default_fold')) is int
              and spec['default_fold'] == 1, 'expected a fixed holdout with private test labels')
        rows = [spec]
    result = {}
    for number, (row, members) in enumerate(zip(rows, expected, strict=True), 1):
        check(isinstance(row, dict) and (entry != BARON or (
            type(row.get('fold')) is int and row['fold'] == number)), 'invalid annotation fold')
        check(all(role not in row and row.get(role + '_donors') == donors
                  for role, donors in zip(ROLES, members, strict=True)), 'frozen donor membership changed')
        result[number] = {role: list(row[role + '_donors']) for role in ROLES}
    return result


def selected_fold(splits, fold):
    if fold is None and len(splits) == 1:
        return 1
    check(type(fold) is int and fold in splits, 'explicit valid integer annotation fold required')
    return fold


def check_population(entry, counts, *, all_donors):
    check(all(type(n) is int and n > 0 for n in counts.values()), 'invalid donor sizes')
    if entry == BARON:
        check(all(BARON_CELLS.get(d) == n for d, n in counts.items()), 'wrong Baron donor size')
    else:
        # A held-out roster cannot account for cells required by the other nonempty donors.
        # 3514 is a source upper bound, not a claim about the count after quality selection.
        total = sum(counts.values())
        population = 1600 if entry == XIN else 3514
        other = sum(len(role) for role in next(_members(entry))) - len(counts)
        check(total + other <= population, 'wrong annotation population')
        if entry == XIN and all_donors:
            check(total == 1600, 'Xin requires all 1600 source cells')
