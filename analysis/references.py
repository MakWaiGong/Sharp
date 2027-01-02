"""Read-only aggregate references. Source associations are not local measurements."""
import csv
import io
from pathlib import Path

from data_pipeline.local import check, parse, read, token


# Pin the reviewed snapshot independently of its per-file digests. Neither the
# source locations in it nor any path supplied as a filter is ever opened.
_INDEX_SHA256 = 'e7ed6419551c1603334136302fc9bedd53f99232ff868855d4941206cecedb73'
_PAPER = ('paper_current', 'paper_internal')


def _rows(root, kind, table):
    filename = token(kind) + '.tsv'
    check(table['file'] == filename, 'invalid evidence table name')
    raw = read(root / filename, expected=table['sha256'])
    reader = csv.DictReader(io.StringIO(raw.decode('utf-8'), newline=''), delimiter='\t', strict=True)
    fields = reader.fieldnames
    check(fields and len(set(fields)) == len(fields), 'invalid evidence header')
    count = 0
    for count, row in enumerate(reader, 1):
        check(None not in row and None not in row.values(), 'incomplete evidence row')
        check(row.get('local_model_execution', 'false') == 'false' and row.get('our_run_status', 'not_run') == 'not_run',
              'local runs cannot be imported as references')
        yield row
    check(count == table['rows'], 'evidence row count mismatch')


def reported(project, *, entry_id=None, task_key=None, kind=None) -> dict:
    """Return unranked source rows, preserving printed values and shared scopes.

    ``paper`` selects the union of ``paper_current`` and ``paper_internal``.
    Entry queries follow explicit source links only. A topic match alone does
    not assign a task-level reference to a cohort. See docs/score_evidence.md.
    """
    for value in (entry_id, task_key, kind):
        if value is not None:
            token(value)
    root = Path(project).absolute() / 'benchmarks' / 'evidence'
    index = parse(read(root / 'index.json', expected=_INDEX_SHA256))
    tables, entries = index['tables'], index['entries']
    check(entry_id is None or entry_id in entries, 'unknown evidence entry')
    check(kind in (None, 'paper') or kind in tables, 'unknown evidence kind')
    selected = tables if kind is None else _PAPER if kind == 'paper' else (kind,)
    counts = dict.fromkeys(selected, 0)
    records, seen = [], set()
    linked = {entry_id} if entry_id is not None else set()
    for name in selected:
        table = tables[name]
        for row in _rows(root, name, table):
            ids = row.get('associated_entry_ids') or row.get('entry_id')
            ids = ids.split(';') if ids else []
            if entry_id is not None and entry_id not in ids:
                continue
            # A pooled source can link two different tasks. Both filters must
            # hold on the same entry, while the returned scope stays intact.
            topics = [entries[e]['task_key'] for e in ids] if ids else [row.get('topic')]
            keys = list(dict.fromkeys(k for k in topics if k))
            if task_key is not None and (task_key not in keys or
                    (entry_id is not None and entries[entry_id]['task_key'] != task_key)):
                continue
            rid = (row.get('score_id') or row.get('reference_id') or row.get('perf_id')
                   or f"{name}:{row['snapshot_row']}")
            check(rid not in seen, 'duplicate evidence id')
            seen.add(rid)
            linked.update(ids)
            row.update(record_id=rid, kind=name, snapshot_file=table['source_file'],
                       entry_ids=ids, task_keys=keys, linked_protocol_ids=[entries[e]['protocol_id'] for e in ids],
                       local_model_execution=False, directly_comparable=False, rankable=False)
            records.append(row)
            counts[name] += 1
    return dict(snapshot=index['snapshot'], index_sha256=_INDEX_SHA256, source_commit=index['source_commit'],
                count=len(records), counts=counts, records=records,
                entry_links={e: entries[e] for e in sorted(linked)},
                reference_only=True, scored=False, rankable=False, directly_comparable=False)
