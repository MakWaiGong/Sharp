"""Offline checks for candidate task pages. No grants, data, or scores are opened."""
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / 'benchmarks/tasks'
MAP = ROOT / 'docs/native_task_map.md'
TEMPLATE = ROOT / '.agents/skills/tme-lab-platform/templates/task.md'
SCOPES = {
    'spatial_domain_identification': (10, 12, 13),
    'cell_type_annotation': (14, 15, 16),
    'batch_integration': (25,),
    'rna_to_protein_prediction': (28,),
    'frozen_cell_embedding': (33,),
    'perturbation_distribution_prediction': (17, 18, 35),
    'treatment_response_prediction': (3, 7, 8, 9, 11, 34, 36),
    'drfs_risk_prediction': (1,),
    'pfs_risk_prediction': (5,),
}


def read(path):
    return path.read_text(encoding='utf-8')


def page(key):
    return read(TASKS / key / 'README.md')


def entries(numbers):
    return [f'API_{n:02d}' for n in numbers]


class NativeTaskDocs(unittest.TestCase):
    def test_direction_routes_and_input_only_partition(self):
        text = read(MAP)
        directions = re.findall(r'^\| (T\w+) \|', text, re.M)
        self.assertCountEqual(directions, ['T1' + c for c in 'abcdefghijklmnopqrst'] + ['T2', 'T3', 'T4', 'T5'])
        links = re.findall(r'\(\.\./benchmarks/tasks/(\w+)/README\.md\) \| ([^|]+) \|', text)
        self.assertCountEqual([key for key, _ in links], SCOPES)
        routed = []
        for key, cell in links:
            found = re.findall(r'API_\d+', cell)
            self.assertCountEqual(found, entries(SCOPES[key]), key)
            routed.extend(found)
        self.assertEqual(len(set(routed)), 21)
        resources = text.split('## 15 个仅输入资源\n', 1)[1].split('\n## ', 1)[0]
        self.assertIn('scope=input_only', resources)
        self.assertIn('task_key=null', resources)
        inputs = re.findall(r'^\| `(API_\d+)` \| `[^`]+` \|', resources, re.M)
        self.assertEqual(len(inputs), 15)
        self.assertCountEqual(routed + inputs, entries(range(1, 37)))

    def test_task_keys_and_template_sections(self):
        titles = re.findall(r'^## .+$', read(TEMPLATE), re.M)
        self.assertEqual(len(titles), 13)
        for key, ids in SCOPES.items():
            with self.subTest(task=key):
                text = page(key)
                self.assertIn(f'任务键：`{key}`', text)
                self.assertEqual(re.findall(r'^## .+$', text, re.M), titles)
                sections = re.split(r'^## .+$', text, flags=re.M)
                self.assertTrue(all(s.strip() for s in sections[1:]))
                self.assertEqual(set(re.findall(r'API_\d+', text)), set(entries(ids)))
                data = re.findall(r'^\| `(API_\d+)` \| `([^`]+)` \|', sections[4], re.M)
                self.assertCountEqual([api for api, _ in data], entries(ids))
                self.assertIn('未测', sections[9])
                self.assertIn('未执行', sections[10])
                for token in ('submit_native', 'check_native_batch', 'score_native', 'replay_native', '](#建设验收)'):
                    self.assertIn(token, sections[11])

    def test_pending_evidence_is_per_protocol_not_approval(self):
        header = read(TEMPLATE).split('### 建设验收\n')[1].strip().splitlines()[2:4]
        protocols = []
        for key, numbers in SCOPES.items():
            with self.subTest(task=key):
                section = page(key).split('## 12 已知问题\n')[1].split('## 13 更新记录\n')[0]
                self.assertIn('**协议准入**：`pending`', section)
                self.assertEqual(section.count('### 建设验收\n'), 1)
                lines = section.split('### 建设验收\n')[1].strip().splitlines()
                self.assertEqual(lines[:4], ['**验收日期**：未验收', '', *header])
                found = []
                for row in lines[4:]:
                    self.assertTrue(row.startswith('|') and row.endswith('|'))
                    cells = [c.strip() for c in row[1:-1].split('|')]
                    self.assertEqual(len(cells), 8)
                    self.assertEqual(cells[1:7], ['`null`', '待核', '待核', '待核', '未评估', '未评估'])
                    protocol = cells[0].strip('`')
                    self.assertRegex(protocol, r'^T[\w.]+$')
                    link = re.fullmatch(r'\[(API_\d+)\]\(([^)]+)\) .+', cells[-1])
                    self.assertIsNotNone(link, row)
                    self.assertEqual(link[2], f'../../native/protocols/{protocol}.yaml')
                    found.append(link[1])
                    protocols.append(protocol)
                self.assertCountEqual(found, entries(numbers))
        self.assertEqual(len(set(protocols)), 21)

    def test_restricted_scopes_and_distinct_endpoints(self):
        expected = {
            'spatial_domain_identification': ('oracle_k=true', 'oracle_k=false', '12/12', '352'),
            'cell_type_annotation': ('fold_only', 'Macro-F1', 'v0.2'),
            'batch_integration': ('cell_type_asw', 'batch_asw_within_cell_type', '非 scIB Overall'),
            'rna_to_protein_prediction': ('SLN111', 'SLN208', 'log1p', '199', '批次隔离不证明供体隔离'),
            'frozen_cell_embedding': ('GSE193321_WMC_symbols', 'wmc_only', '149', '57,216'),
            'perturbation_distribution_prediction': ('非配对', 'sci-Plex3', '排除 4i', '256', '不是决定系数'),
            'treatment_response_prediction': ('预测表达', '不混池', '11/4/4', '作者预测重评', '原报告未声明'),
            'drfs_risk_prediction': ('DRFS', 'drfs_even_time_years', 'c_index', '可比对数'),
            'pfs_risk_prediction': ('PFS', 'pfs.time', 'c_index', '可比对数', '六个月'),
        }
        for key, tokens in expected.items():
            with self.subTest(task=key):
                text = page(key)
                for token in tokens:
                    self.assertIn(token, text)
        rows = re.findall(r'^\| `(\w+)` \| (\d+) \| (\d\.\d{4}) \| (\d\.\d{4}) \|$',
                          page('treatment_response_prediction'), re.M)
        self.assertEqual(len(rows), 8)
        self.assertEqual(len({row[0] for row in rows}), 8)
        self.assertEqual(sum(int(row[1]) for row in rows), 234)

    def test_links_stay_in_project_and_never_select_a_legacy_sdk(self):
        for doc in [MAP, *(TASKS / key / 'README.md' for key in SCOPES)]:
            with self.subTest(doc=doc):
                text = read(doc)
                self.assertNotRegex(text, r'(?i)\bzlab\b|PartnerBenchmark|/(?:data|home|mnt)/\w+/|[a-z]:\\')
                for href in re.findall(r'\]\(([^)]+)\)', text):
                    path = href.partition('#')[0]
                    self.assertNotRegex(path, r'[:\\]|^/')
                    dest = (doc.parent / path).resolve() if path else doc
                    self.assertIn(ROOT, dest.parents)
                    if dest == MAP or TASKS in dest.parents:
                        self.assertTrue(dest.is_file() and dest.stat().st_size, href)
