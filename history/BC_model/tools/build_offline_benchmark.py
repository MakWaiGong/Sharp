"""Build a deterministic, data-free scoring zipapp from the same sources as benchmark.py."""
import hashlib
from pathlib import Path
import sys
import zipfile

MODULES = ('__init__','benchmark_cli','benchmark_replay','benchmark_spatial','benchmark_suite',
           'joint_split','metrics','offline_benchmark','paired_benchmark','research_access',
           'task_json','task_protocol')


def build(dest):
    root=Path(__file__).resolve().parents[1]/'src/bc_model'
    def member(name):
        info=zipfile.ZipInfo(name)
        info.create_system=0  # Canonical metadata on both Windows and Linux.
        return info
    with zipfile.ZipFile(dest,'x') as z:
        z.writestr(member('__main__.py'), 'from bc_model.benchmark_cli import main\nraise SystemExit(main())\n')
        for name in MODULES:
            z.writestr(member('bc_model/'+name+'.py'),(root/(name+'.py')).read_bytes())
    print(hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__=='__main__':
    build(Path(sys.argv[1]))
