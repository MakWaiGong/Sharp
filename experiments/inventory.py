"""Read-only repository information. Never load model code, local settings or run data."""
import ast
import hashlib
import json
from pathlib import Path
import re

from data_pipeline.local import check, mapping, read, token
from data_pipeline.protocols import forecasts
from .planning import preview, validate_plan


def load(root, path):
    return mapping(read(root / path))


def _definitions(folder, suffix):
    """Fail instead of silently dropping an unreadable directory or following a link."""
    check(not folder.is_symlink() and folder.resolve(strict=True) == folder and folder.is_dir(),
          'expected a standalone source directory')
    for path in sorted(folder.iterdir()):
        if path.name.startswith('.') or path.name == '__pycache__':
            continue
        check(not path.is_symlink(), 'linked definition or source directory')
        if path.is_dir():
            yield from _definitions(path, suffix)
        elif path.suffix == suffix:
            yield path


def _registry(doc, key):
    check(type(doc.get('schema', 1)) is int and doc.get('schema', 1) == 1,
          'unsupported registry schema')
    entries = doc.get(key)
    # Explicit empty maps are valid. Missing files/keys or unresolved references are not.
    check(isinstance(entries, dict), 'missing or invalid ' + key)
    for name, row in entries.items():
        token(name)
        check(isinstance(row, dict), 'invalid ' + key + ' record')
    return entries


def _method(name, spec, sources, root):
    kind = token(spec.get('kind'))
    status = token(spec.get('status', 'unspecified'))
    source = spec.get('source_id')
    if kind == 'adapter' or source is not None:
        check(isinstance(source, str) and source in sources, f'{name}: unknown upstream')
    if spec.get('directory') is not None:
        check(re.fullmatch(r'[a-z][a-z0-9_]*', name) and spec['directory'] == f'methods/{name}',
              f'{name}: unexpected path')
        for folder in ('src', 'scripts'):
            path = root / spec['directory'] / folder / '__init__.py'
            check(path.resolve() == path and path.is_file(), f'{name}: missing {folder} package')
    entry = spec.get('entrypoint')
    check(entry is None or (isinstance(entry, str) and entry.strip()), 'invalid method entrypoint')
    return dict(id=name, kind=kind, status=status, source_id=source, entrypoint_declared=entry is not None)


class Inventory:
    """One snapshot per request. No second registry and no cached approvals."""

    def __init__(self, project='.', *, loader=load):
        root = self.root = Path(project).absolute()
        check(root.resolve(strict=True) == root, 'linked project root')
        self.sources = _registry(loader(root, 'third_party/sources.yaml'), 'sources')
        self.methods = _registry(loader(root, 'methods/registry.yaml'), 'methods')
        self.method_cards = {k: _method(k, self.methods[k], self.sources, root) for k in sorted(self.methods)}
        self.tasks = {spec['id']: (spec, card) for spec, card in forecasts(root / 'benchmarks')}
        self.native = None
        if (root / 'benchmarks/native').exists():
            from data_pipeline.native import Catalog
            self.native = Catalog(root / 'benchmarks')
        self.plans = {}
        for path in _definitions(root / 'experiments/paper', '.yaml'):
            plan = loader(root, path.relative_to(root).as_posix())
            name, task = token(plan.get('id')), token(plan.get('benchmark'))
            check(name not in self.plans, 'Duplicate experiment ID')
            check(task in self.tasks, f'{name}: unknown protocol')
            validate_plan(plan, self.tasks[task][0], self.methods)
            self.plans[name] = plan

    def _summary(self, plan):
        card = self.tasks[plan['benchmark']][1]
        used = sorted({v['method'] for v in plan['variants']})
        blockers = []
        if card['status'] != 'approved':
            blockers.append('protocol_pending')
        if plan['status'] != 'approved':
            blockers.append('plan_pending')
        for key in used:
            method = self.method_cards[key]
            if not method['entrypoint_declared']:
                blockers.append('entrypoint_missing:' + key)
            if method['status'] != 'ready':
                blockers.append('method_not_ready:' + key)
        return dict(id=plan['id'], status=plan['status'], protocol=card['id'], methods=used,
                    variants=len(plan['variants']), blockers=blockers)

    def overview(self):
        plans = [self._summary(self.plans[k]) for k in sorted(self.plans)]
        counts = dict(sources=len(self.sources), methods=len(self.methods),
                      planned_methods=sum(m['status'] == 'planned' for m in self.method_cards.values()),
                      entrypoints_declared=sum(m['entrypoint_declared'] for m in self.method_cards.values()),
                      ready_with_entrypoint=sum(m['status'] == 'ready' and m['entrypoint_declared']
                                                for m in self.method_cards.values()),
                      approved_protocol_versions=sum(card['status'] == 'approved' for _, card in self.tasks.values()),
                      protocol_versions=len(self.tasks), experiments=len(plans),
                      variants=sum(p['variants'] for p in plans))
        result = dict(audit='metadata_only', counts=counts, methods=list(self.method_cards.values()),
                      protocols=[card for _, card in self.tasks.values()], experiments=plans)
        if self.native is not None:
            result['native'] = self.native.summary()
        return result

    def preview(self, experiment, *, fold, stage):
        check(token(experiment) in self.plans, 'unknown experiment')
        plan = self.plans[experiment]
        spec, card = self.tasks[plan['benchmark']]
        result = preview(plan, spec, self.methods, fold=fold, stage=stage)
        summary = self._summary(plan)
        methods = {k: self.methods[k] for k in summary['methods']}
        sources = {m['source_id']: self.sources[m['source_id']] for m in methods.values() if m.get('source_id')}
        # Preserve legacy preview_id: bind the reviewed definitions separately, not just the feature lists.
        context = dict(schema=1, plan=plan, methods=methods, sources=sources, fold=fold, stage=stage,
                       protocol_sha256=card['protocol_sha256'])
        try:
            raw = json.dumps(context, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        except (TypeError, ValueError):
            raise ValueError('non-JSON experiment metadata') from None
        return dict(result, preview_sha256=hashlib.sha256(raw).hexdigest(),
                    protocol_sha256=card['protocol_sha256'], missing_fields=card['missing_fields'],
                    blockers=summary['blockers'])

    def audit(self, *, require_sdk=False):
        body = read(self.root / 'README.md').decode('utf-8')
        check('```mermaid' in body and 'flowchart TD' in body, 'Missing project map')
        for rel in re.findall(r'\]\(([^)#]+)\)', body):
            if '://' not in rel:
                path = self.root / rel
                check(not Path(rel).is_absolute() and '..' not in Path(rel).parts and path.resolve() == path
                      and path.is_file(), 'Invalid README link: ' + rel)
        modules = [self.root / 'tme_lab.py'] if (self.root / 'tme_lab.py').is_file() else []
        if require_sdk:
            check(modules and all((self.root / name).is_file() for name in (
                'data_pipeline/protocols.py', 'experiments/planning.py', 'experiments/submission.py',
                'experiments/inventory.py', 'evaluation/__init__.py', 'evaluation/scalar.py')),
                'incomplete platform source tree')
            check(self.native is not None and all((self.root / name).is_file() for name in (
                'data_pipeline/native_views.py', 'experiments/native_runs.py', 'evaluation/native_batch.py',
                'analysis/native_report.py', 'analysis/references.py')), 'incomplete native source tree')
        for layer in ('data_pipeline', 'experiments', 'evaluation', 'analysis', 'visualization', 'biology'):
            folder = self.root / layer
            if folder.exists() or folder.is_symlink():
                modules.extend(_definitions(folder, '.py'))
        for path in modules:
            _check_imports(self.root, path)
        result = dict(audit='source_only', counts=self.overview()['counts'], modules_checked=len(modules))
        if self.native is not None:
            from analysis.references import reported
            for family in {row['family'] for row in self.native.entries.values()}:
                for directory in ('data_pipeline/readers', 'evaluation'):
                    check((self.root / directory / (family + '.py')).is_file(), 'missing native implementation')
            result['native'] = self.native.audit()
            result['reference_rows'] = reported(self.root)['count']
        return result


def _check_imports(root, path):
    """Static dependency policy, not a sandbox or a dynamic-import detector."""
    rel = path.relative_to(root).as_posix()
    try:
        tree = ast.parse(read(path), filename=rel)
    except SyntaxError:
        raise ValueError('invalid Python: ' + rel) from None
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and not node.level:
            names = [node.module or '']
        else:
            continue
        for name in names:
            check(name.split('.')[0] not in {'methods', 'third_party', 'history', 'zlab'},
                  f'{rel}:{node.lineno}: prohibited dependency {name}')
