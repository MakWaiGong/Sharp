"""Check a paper review package outside the checkout. No copying, approval or model execution."""
import argparse
import csv
import json
from pathlib import Path, PurePosixPath
import re
import sys

from preflight import ROOT, ordinary, require, sha256


GATES = ('scope', 'data', 'split', 'source', 'metrics', 'figures', 'api', 'docs', 'rehearsal')
HEADERS = {'gates.tsv': ['gate', 'status', 'evidence', 'sha256', 'note'],
           'migration.tsv': ['source', 'target', 'action', 'sha256', 'prior_sha256']}
DEST = {'analysis', 'benchmarks', 'biology', 'data_pipeline', 'docs', 'evaluation',
        'experiments', 'methods', 'tests', 'visualization'}


def rows(base, name):
    with ordinary(base / name).open(encoding='utf-8-sig', newline='') as stream:
        table = csv.reader(stream, delimiter='\t', strict=True)
        require(next(table, None) == HEADERS[name], 'invalid header: ' + name)
        for row in table:
            require(len(row) == len(HEADERS[name]) and all(x == x.strip() and
                    (not x or x.isprintable()) for x in row), f'invalid row: {name}:{table.line_num}')
            yield row


def inside(base, rel, allowed):
    p = PurePosixPath(rel)
    require(len(p.parts) >= 2 and p.parts[0] in allowed and rel == p.as_posix()
            and not set('\\:*?[]').intersection(rel) and all(not x.startswith('.') and
            x == x.strip() and not x.endswith('.') for x in p.parts), 'invalid relative path')
    path = base
    for part in p.parts:
        require(not path.exists() or path.is_dir(), 'blocked parent')
        path = path / part
        require(not path.is_symlink(), 'linked path')
    require(path.resolve() == path and base in path.parents, 'escaped package or repository')
    return path


def verified(path, expected):
    require(re.fullmatch('[0-9a-f]{64}', expected) and sha256(path) == expected
            and path.stat().st_size, 'empty file or SHA-256 mismatch')


def check_gates(base):
    report = ordinary(base / 'acceptance.md').read_text(encoding='utf-8-sig')
    require(report.strip() and '【包标识】' not in report and '待填写' not in report, 'incomplete report')
    states = {}
    for gate, status, evidence, digest, note in rows(base, 'gates.tsv'):
        require(gate in GATES and gate not in states, 'unknown or repeated gate')
        require(status in ('PASS', 'PARTIAL', 'BLOCKED') and note, 'invalid status or note')
        if status == 'PASS' or evidence or digest:
            verified(inside(base, evidence, {'evidence'}), digest)
        states[gate] = status
    require(set(states) == set(GATES), 'missing gate')
    return states


def staged(folder):
    for item in folder.iterdir():
        require(not item.is_symlink(), 'linked stage entry')
        if item.is_dir():
            yield from staged(item)
        else:
            yield ordinary(item)


def check_routes(base, root):
    sources, targets, parents = set(), set(), set()
    for source, target, action, digest, prior in rows(base, 'migration.tsv'):
        require(source not in sources, 'duplicate source')
        verified(inside(base, source, {'staging'}), digest)
        sources.add(source)
        if action == 'hold':
            require(target == prior == '-', 'hold must not name a target')
            continue
        require(action in ('copy', 'reuse', 'replace'), 'unsupported action')
        path = inside(root, target, DEST)
        key = PurePosixPath(target.casefold())
        require(key.suffix in {'.py', '.md', '.json', '.tsv', '.csv', '.yaml', '.yml', '.toml'}
                and '.local.' not in str(key) and not {'private','raw','targets','weights','runs','cache',
                'restricted','history','archive','incoming','staging'}.intersection(key.parts)
                and key.name not in {'truth.json','submission.json','inputs.json'}, 'unsupported target')
        require(key not in targets and key not in parents and targets.isdisjoint(key.parents), 'target conflict')
        targets.add(key)
        parents.update(key.parents)
        if action == 'copy':
            require(prior == '-' and not path.exists(), 'copy collision')
        else:
            verified(path, prior)
            require((digest == prior) == (action == 'reuse'), 'incorrect reuse or replacement')
    require(targets, 'no proposed targets')
    require(sources == {p.relative_to(base).as_posix() for p in staged(base / 'staging')},
            'unlisted staged file')
    return len(sources), len(targets)


def review(root, base):
    require(base.is_absolute() and base.resolve(strict=True) == base and base.is_dir()
            and not base.is_relative_to(root) and not root.is_relative_to(base),
            'expected an independent absolute package directory')
    states = check_gates(base)
    sources, targets = check_routes(base, root)
    status = next((s for s in ('BLOCKED', 'PARTIAL') if s in states.values()), 'READY_FOR_REVIEW')
    return dict(state=status, approved=False, gates=states, sources=sources, targets=targets,
                migration_sha256=sha256(base / 'migration.tsv'), evidence_table_sha256=sha256(base / 'gates.tsv'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('package', type=Path)
    args = parser.parse_args()
    try:
        require(Path.cwd().resolve() == ROOT and not (ROOT / '.dsh-remote-meta.json').exists(),
                'run at the actual project root')
        result = review(ROOT, args.package)
    except (OSError, ValueError, RuntimeError, csv.Error) as exc:
        print(json.dumps(dict(state='INVALID', approved=False,
                              error=str(exc) if type(exc) is ValueError else 'unavailable or invalid package')))
        sys.exit(2)
    print(json.dumps(result))
    sys.exit(0 if result['state'] == 'READY_FOR_REVIEW' else 1)
