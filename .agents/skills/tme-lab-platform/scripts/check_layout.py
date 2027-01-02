"""Read-only skill, template and current protocol evidence checks. Uses the SDK registry."""
import argparse
import json
import os
from datetime import date
from pathlib import Path
import re
import sys

from preflight import ROOT, SKILL, ordinary, require, version
from check_acceptance import GATES, rows

sys.path.insert(0, str(ROOT))
from data_pipeline.local import mapping, read, token
from experiments.inventory import Inventory


REQUIRED = ('SKILL.md', 'CHANGELOG.md', 'references/handoff.md', 'references/runtime.md',
            'references/research.md', 'templates/task.md', 'templates/experiment.md',
            'templates/acceptance.md', 'templates/incoming.md', 'templates/gates.tsv',
            'templates/migration.tsv', 'templates/reported.tsv', 'scripts/preflight.py',
            'scripts/check_layout.py', 'scripts/check_acceptance.py')
HEADER = '| 协议 | 数据版本 | 数据 | 工程 | 文献 | 原协议复现 | 公平排名 | 证据与限制 |'
STATES = {'就绪', '部分', '未就绪', '待核'}


def sections(text):
    require(re.findall(r'^## (\d\d)\s+', text, re.M) == [f'{i:02}' for i in range(1, 14)],
            'expected 13 ordered task sections')
    return re.split(r'^## \d\d [^\n]+$', text, flags=re.M)


def target(root, doc, rel):
    require(rel and not Path(rel).is_absolute() and not set(':\\?').intersection(rel), 'invalid link')
    p = Path(os.path.abspath(doc.parent / rel))
    require(root in p.parents and p.resolve() == p, 'link outside repository or symbolic')
    return p


def governance(root):
    number = version(root)
    skill = root / SKILL
    text = read(skill / 'SKILL.md').decode('utf-8')
    head, body = text.split('\n---\n', 1)
    spec = mapping(head[4:])
    require(spec.get('name') == 'tme-lab-platform' and isinstance(spec.get('description'), str)
            and spec['description'].strip() and spec.get('disable-model-invocation', False) is False
            and spec.get('user-invocable', True) is True and spec['metadata']['version'] == number,
            'invalid or disabled project skill')
    require(re.findall(r'^(\d+)\. \*\*', body, re.M) == [str(n) for n in range(1, 14)], 'missing skill rule')
    for doc in [root/'AGENTS.md', root/'benchmarks/INTAKE.md', *(skill/k for k in REQUIRED)]:
        contents = read(doc).decode('utf-8')
        require(contents.strip(), 'empty resource')
        if doc.suffix == '.md':
            for link in re.findall(r'\]\(([^)]+)\)', contents):
                if not link.startswith(('#', 'https://')):
                    ordinary(target(root, doc, link.split('#')[0]))
    template = sections(read(skill/'templates/task.md').decode('utf-8'))
    require(HEADER in template[12] and '### 建设验收' in template[12], 'bad acceptance table template')
    gates = list(rows(skill/'templates', 'gates.tsv'))
    require(tuple(r[0] for r in gates) == GATES and all(r[1:4] == ['PARTIAL','',''] for r in gates),
            'invalid gate template or preset approval')
    require(not list(rows(skill/'templates','migration.tsv')), 'migration template must be empty')
    return number


def evidence(root, doc, cell):
    links = re.findall(r'\[[^\]]+\]\(([^)]+)\)', cell)
    require(links, 'missing evidence link')
    for link in links:
        p = target(root, doc, link)
        parts = p.relative_to(root).parts
        require(p != doc and parts[0] in {'docs','tests','benchmarks','evaluation','analysis',
                'visualization','data_pipeline','experiments','biology'} and not any(
                x.startswith('.') or '.local.' in x.lower() or x.lower() in {'history','private','restricted',
                'staging','incoming','archive','cache','raw','runs','weights','targets'} for x in parts)
                and p.name not in {'truth.json','submission.json','inputs.json'} and ordinary(p).stat().st_size,
                'non-formal evidence')


def task_rows(root, key, expected):
    doc = root/'benchmarks/tasks'/token(key)/'README.md'
    page = sections(read(doc).decode('utf-8'))
    require(page[12].count('### 建设验收\n') == 1 and '](#建设验收)' in page[11], 'missing acceptance section')
    section = page[12].partition('### 建设验收\n')[2].strip().splitlines()
    require(len(section) >= 5 and section[0].startswith('**验收日期**：') and section[2] == HEADER
            and section[3] == '|---|---|---|---|---|---|---|---|', 'bad acceptance table')
    stamp = section[0].split('：',1)[1]
    require(date.fromisoformat(stamp).isoformat() == stamp and page[13].strip().startswith('- '+stamp+'：'),
            'acceptance and update dates disagree')
    seen, result = set(), []
    for line in section[4:]:
        require(line.startswith('|') and line.endswith('|'), 'acceptance table must be contiguous')
        cells = [s.strip() for s in line[1:-1].split('|')]
        require(len(cells) == 8 and set(cells[2:5]) <= STATES and
                set(cells[5:7]) <= STATES | {'未评估','不适用'}, 'bad acceptance row')
        scope = tuple(x.strip('`') for x in cells[:2])
        require(scope in expected and scope not in seen, 'duplicate, unapproved or wrong-version scope')
        require(cells[6] != '就绪', 'development-only scorer cannot certify ranking')
        evidence(root, doc, cells[-1])
        seen.add(scope)
        result.append(dict(task=key, protocol=scope[0], cohort_version=scope[1], date=stamp,
                           data=cells[2], engineering=cells[3], literature=cells[4],
                           replication=cells[5], ranking=cells[6], built=cells[2:5] == ['就绪']*3,
                           page=doc.relative_to(root).as_posix(), evidence=cells[-1]))
    require(seen == expected, 'missing approved scope')
    return result


def inspect(root=ROOT):
    number = governance(root)
    inventory = Inventory(root)
    approved, pending = {}, []
    for code, (spec, card) in inventory.tasks.items():
        if card['status'] == 'approved':
            key = token(spec.get('task_key', code))
            approved.setdefault(key, set()).add((code, card['cohort_version']))
        else:
            pending.append(code)
    official = [row for key in sorted(approved) for row in task_rows(root, key, approved[key])]
    return dict(skill='tme-lab-platform', version=number, counts=inventory.overview()['counts'],
                pending=pending, formal_rows=official, built_scopes=sum(r['built'] for r in official),
                grants_write_access=False, evidence_content_verified=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--print-status', action='store_true', help='include the current formal rows as JSON')
    args = parser.parse_args()
    try:
        result = inspect()
        if not args.print_status:
            result['formal_rows'] = len(result['formal_rows'])
        print(json.dumps(result, ensure_ascii=False))
    except (ValueError, OSError, TypeError, KeyError, RuntimeError) as exc:
        sys.exit('Governance check failed: ' + str(exc))
