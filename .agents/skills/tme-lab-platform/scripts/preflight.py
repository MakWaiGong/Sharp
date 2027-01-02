"""Read-only Git and interpreter preflight. No local config, training or data imports."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import socket
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[4]
SKILL = '.agents/skills/tme-lab-platform'


def require(ok, why):
    if not ok:
        raise ValueError(why)


def ordinary(path):
    require(path.resolve(strict=True) == path and path.is_file() and path.stat().st_nlink == 1,
            'expected standalone file: ' + path.name)
    return path


def sha256(path):
    h = hashlib.sha256()
    with ordinary(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def version(base):
    entry = ordinary(base / 'AGENTS.md').read_text(encoding='utf-8')
    doc = ordinary(base / SKILL / 'SKILL.md').read_text(encoding='utf-8')
    header, delim, body = doc.partition('\n---\n')
    match = re.search(r'^metadata:\n  version: "(\d+\.\d+\.\d+)"$', header, re.M)
    require(header.startswith('---\n') and delim and body.strip() and match
            and re.findall('^name: (.+)$', header, re.M) == ['tme-lab-platform'], 'invalid skill header')
    value = match[1]
    log = ordinary(base / SKILL / 'CHANGELOG.md').read_text(encoding='utf-8')
    require(f'({SKILL}/SKILL.md)' in entry and f'tme-lab-platform@{value}' in entry
            and log.partition('## ')[2].startswith(value + ' '), 'entry, skill and changelog disagree')
    return value


def inspect(root=ROOT):
    require(Path.cwd().resolve() == root and (root / '.git').exists(), 'run at the actual Git root')
    require(not any((root / p).exists() for p in ('.remote-ssh.json', '.dsh-remote-meta.json')),
            'remote workspace mirror is not a checkout')
    require(sys.version_info >= (3, 10), 'Python 3.10+ required')
    ordinary(root / 'tme_lab.py')

    def git(*args):
        return subprocess.check_output(['git', '--no-optional-locks', '-C', str(root), *args],
                                       timeout=15, stderr=subprocess.PIPE).decode(errors='replace').rstrip('\n')

    require(Path(git('rev-parse', '--show-toplevel')).resolve() == root, 'wrong repository')
    require(not git('ls-files', '-u'), 'unresolved merge')
    branch = git('branch', '--show-current') or None
    head = git('rev-parse', '--verify', 'HEAD') if git('rev-parse', '--revs-only', 'HEAD') else None
    entries = git('status', '--porcelain', '-z', '--no-renames', '--untracked-files=normal').count('\0')
    return dict(host=socket.gethostname(), root=str(root), branch=branch, head=head,
                status_entries=entries, python=sys.executable, python_version=sys.version.split()[0],
                skill_version=version(root), skill_sha256=sha256(root / SKILL / 'SKILL.md'),
                grants_write_access=False, data_checked=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('host', 'branch', 'head', 'python'):
        parser.add_argument('--expect-' + key, dest=key)
    expected = vars(parser.parse_args())
    try:
        result = inspect()
        for key, val in expected.items():
            require(val is None or result[key] == val, 'unexpected ' + key)
        print(json.dumps(result, ensure_ascii=False))
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit('Preflight stopped: ' + str(exc))
