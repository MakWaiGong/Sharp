"""Offline governance checks: only synthetic metadata, never real grants or truth."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest

from experiments.inventory import Inventory


ROOT = Path(__file__).resolve().parents[1]
SKILL = Path('.agents/skills/tme-lab-platform')
SCRIPTS = SKILL / 'scripts'


def put(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content.encode('utf-8'))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def invoke(root, script, *args, code=0, cwd=None):
    opts = ['-B'] if script == 'check_layout.py' else ['-B', '-S']
    proc = subprocess.run([sys.executable, *opts, str(root/SCRIPTS/script), *map(str,args)],
                          cwd=cwd or root, capture_output=True, text=True, timeout=12)
    if proc.returncode != code:
        raise AssertionError((proc.returncode, proc.stdout, proc.stderr))
    return json.loads(proc.stdout) if proc.stdout else proc.stderr


class Project(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        r = self.root = Path(tmp.name).resolve()/'project'
        shutil.copytree(ROOT/SKILL, r/SKILL, ignore=shutil.ignore_patterns('__pycache__'))
        # Copy only public sources needed for the independent checker.
        for name in ['AGENTS.md','PLATFORM.md','README.md','tme_lab.py','docs/handbook.md',
                     'benchmarks/INTAKE.md','benchmarks/README.md','data_pipeline/README.md','methods/README.md',
                     'experiments/README.md','evaluation/README.md','data_pipeline/__init__.py',
                     'data_pipeline/local.py','data_pipeline/protocols.py','experiments/__init__.py',
                     'experiments/inventory.py','experiments/planning.py']:
            (r/name).parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(ROOT/name,r/name)
        put(r/'methods/registry.yaml','schema: 1\nmethods: {}\n')
        put(r/'third_party/sources.yaml','schema: 1\nsources: {}\n')
        (r/'benchmarks/forecasting').mkdir()
        (r/'experiments/paper').mkdir()

    def test_zero_inventory_is_not_missing_inventory(self):
        status=invoke(self.root,'check_layout.py','--print-status')
        self.assertEqual(status['formal_rows'],[])
        self.assertEqual(status['pending'],[])
        self.assertTrue(all(n==0 for n in status['counts'].values()))
        self.assertFalse(status['grants_write_access'])
        put(self.root/'methods/registry.yaml','schema: 1\n')
        with self.assertRaisesRegex(ValueError, 'missing or invalid'):
            Inventory(self.root)

    def test_no_false_ready_or_dangling_plans(self):
        put(self.root/'methods/registry.yaml','methods: {foo: {kind: statistical, status: planned}}\n')
        counts=Inventory(self.root).overview()['counts']
        self.assertEqual((counts['methods'],counts['planned_methods'],counts['ready_with_entrypoint']), (1,1,0))
        put(self.root/'experiments/paper/orphan.yaml','id: demo\nbenchmark: unknown\n')
        with self.assertRaisesRegex(ValueError,'unknown protocol'):
            Inventory(self.root)

    def test_preflight_identity_and_wrong_root(self):
        r=self.root
        self.assertIn('actual Git root',invoke(r,'preflight.py',code=1))
        subprocess.run(['git','init','--quiet','--initial-branch=sandbox'],cwd=r,check=True)
        result=invoke(r,'preflight.py','--expect-host',socket.gethostname(),'--expect-branch','sandbox')
        self.assertFalse(result['grants_write_access'] or result['data_checked'])
        self.assertIsNone(result['head'])
        self.assertEqual(result['skill_version'],'1.1.0')
        self.assertIn('unexpected branch',invoke(r,'preflight.py','--expect-branch','different',code=1))
        self.assertIn('actual Git root',invoke(r,'preflight.py',cwd=r/'docs',code=1))

    def test_version_and_invocation_mismatch(self):
        p=self.root/SKILL/'SKILL.md'
        old=p.read_text(encoding='utf-8')
        put(p,old.replace('1.1.0','9.9.9'))
        self.assertIn('disagree',invoke(self.root,'check_layout.py',code=1))
        put(p,old.replace('metadata:', 'disable-model-invocation: true\nmetadata:'))
        self.assertIn('disabled',invoke(self.root,'check_layout.py',code=1))

    def test_approved_page_coverage_evidence_and_no_automatic_ranking(self):
        r=self.root
        spec=dict(id='fake_v1',task_key='mock',unit='patient',target='t1',input_phase='baseline',
                  target_phase='early_on_treatment',metric='patient_mae',cohort_version='test_v1',
                  status='approved',allowed_features=['t0'],split_version='split',phenotype_rules='fixed',
                  budget='fixed',failure_rule='require_complete')
        put(r/'benchmarks/forecasting/fake_v1.yaml',json.dumps(spec))
        self.assertIn('failed',invoke(r,'check_layout.py',code=1))
        page=r/'benchmarks/tasks/mock/README.md'
        template=(r/SKILL/'templates/task.md').read_text(encoding='utf-8')
        text=template.replace('YYYY-MM-DD','2026-12-31').replace('| 协议ID | 目录版本 | 待核 | 待核 | 待核 |',
              '| fake_v1 | test_v1 | 就绪 | 就绪 | 就绪 |').replace('替换为正式证据链接、覆盖与缺口','[test](proof.md)')
        put(page,text)
        self.assertIn('failed',invoke(r,'check_layout.py',code=1))
        put(page.parent/'proof.md','synthetic evidence')
        result=invoke(r,'check_layout.py','--print-status')
        self.assertEqual(result['built_scopes'],1)
        self.assertFalse(result['evidence_content_verified'])
        for bad in (text.replace('test_v1','other'),text.replace('proof.md','../private/proof.md'),
                    text.replace('未评估 | 未评估','未评估 | 就绪'),text.replace('## 03 ','## 08 ')):
            put(page,bad)
            self.assertIn('failed',invoke(r,'check_layout.py',code=1))


class Package(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base=Path(tmp.name).resolve()
        self.r=base/'checkout'
        self.p=base/'review'
        shutil.copytree(ROOT/SCRIPTS, self.r/SCRIPTS,ignore=shutil.ignore_patterns('__pycache__'))
        put(self.p/'acceptance.md','Synthetic request; no authorization.')
        proof=put(self.p/'evidence/report.md','Synthetic only')
        with (ROOT/SKILL/'templates/gates.tsv').open(encoding='utf-8') as f:
            self.gates=list(csv.reader(f,delimiter='\t'))
        for row in self.gates[1:]:
            row[1:4]=['PASS','evidence/report.md',proof]
        with (ROOT/SKILL/'templates/migration.tsv').open(encoding='utf-8') as f:
            self.routes=list(csv.reader(f,delimiter='\t'))
        for action in ('copy','replace','reuse','hold'):
            source='staging/'+action+'.md'
            dest='docs/'+action+'.md' if action!='hold' else '-'
            digest=put(self.p/source,'new')
            before=put(self.r/dest, 'old' if action=='replace' else 'new') if action in ('replace','reuse') else '-'
            self.routes.append([source,dest,action,digest,before])

    def review(self,code):
        for name,rows in [('gates.tsv',self.gates),('migration.tsv',self.routes)]:
            with (self.p/name).open('w',encoding='utf-8',newline='') as f:
                csv.writer(f,delimiter='\t',lineterminator='\n').writerows(rows)
        res=invoke(self.r,'check_acceptance.py',self.p,code=code)
        self.assertFalse(res['approved'])
        return res['state']

    def test_status_is_not_permission_and_no_copy(self):
        self.assertEqual(self.review(0),'READY_FOR_REVIEW')
        self.assertFalse((self.r/'docs/copy.md').exists())
        self.assertEqual((self.r/'docs/replace.md').read_text(), 'old')
        self.gates[1][1]='PARTIAL'
        self.assertEqual(self.review(1),'PARTIAL')
        self.gates[2][1]='BLOCKED'
        self.assertEqual(self.review(1),'BLOCKED')

    def test_duplicate_gate_missing_gate_and_drift(self):
        row=self.gates.pop()
        self.assertEqual(self.review(2),'INVALID')
        self.gates.append(self.gates[1])
        self.assertEqual(self.review(2),'INVALID')
        self.gates[-1]=row
        put(self.p/'evidence/report.md','changed')
        self.assertEqual(self.review(2),'INVALID')

    def test_reject_target_escape_conflicts_and_unlisted_assets(self):
        for target in ('docs/../else.md','/outside.md','docs/x.local.yaml','data/raw/x.md',
                       'docs/truth.json','docs/REUSE.md','docs/reuse.md/child.md','docs/.hidden.md'):
            self.routes[1][1]=target
            with self.subTest(target=target):
                self.assertEqual(self.review(2),'INVALID')
        self.routes[1][1]='docs/copy.md'
        put(self.p/'staging/extra.md','x')
        self.assertEqual(self.review(2),'INVALID')

    def test_reject_prior_or_source_drift(self):
        put(self.r/'docs/replace.md','parallel change')
        self.assertEqual(self.review(2),'INVALID')
        put(self.r/'docs/replace.md','old')
        put(self.p/'staging/copy.md','altered')
        self.assertEqual(self.review(2),'INVALID')

    @unittest.skipUnless(os.name=='posix','POSIX link semantics')
    def test_no_symlinks_or_hardlinks(self):
        (self.r/'docs/link').symlink_to(self.p,target_is_directory=True)
        self.routes[1][1]='docs/link/new.md'
        self.assertEqual(self.review(2),'INVALID')
        self.routes[1][1]='docs/copy.md'
        os.link(self.p/'evidence/report.md',self.p/'other')
        self.assertEqual(self.review(2),'INVALID')
