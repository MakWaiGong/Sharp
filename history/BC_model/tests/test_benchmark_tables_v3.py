"""Synthetic in-memory summaries; no local results tree or pytest required."""
import csv
from io import BytesIO, StringIO
from itertools import product
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from zipfile import ZipFile

with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1] / 'tools'), *sys.path]):
    import benchmark_tables_v3 as tables
    from export_benchmark_matrix import public_rows


def _archive(files):
    blob = BytesIO()
    with ZipFile(blob, 'w') as z:
        for name, rows in files.items():
            text = StringIO()
            writer = csv.DictWriter(text, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
            z.writestr(name, text.getvalue())
    return blob


def _corruptions(rows, changes):
    yield 'missing', rows[1:]
    yield 'extra', [rows[0], *rows]
    yield 'duplicate', [rows[1], *rows[1:]]
    for field, value in changes:
        yield (field, value), [rows[0] | {field: value}, *rows[1:]]


class TestBenchmarkTables(unittest.TestCase):
    def setUp(self):
        self.probes = [dict(cohort=c, representation=m, n_cells=100+i, n_patients=7, folds=5,
                            macro_f1=.6875 if c == 'danenberg2022breast' else .125)
                       for i, c in enumerate(tables.COHORTS) for m in tables.PROBES]
        models = ('NicheFlow', 'RPCFlow', 'SPFlow')
        self.runs = [{'run_id': i, 'test/x/mae': i, 'test/nn_class/f1': .75,
                      'test/spd/mean': .03125, 'test/psd/mean': .015625} for i in (4, 0, 2, 1, 3)]
        self.flows = {f'eval_main/{m}_{o}_{d}.csv': self.runs for m, o, d in
                      product(models, ('CFM', 'GVFM', 'GLVFM'), ('MED', 'MBA', 'ABD'))}
        self.doc = {
            'published_probe_macro_f1': {
                m: {'danenberg2022breast': .6875, 'nine_cohort_equal_mean': .1875}
                for m in tables.PROBES},
            'published_med_glvfm_five_run_mean': {
                m: {'test/x/mae': 2., 'test/nn_class/f1': .75, 'test/spd/mean': .03125}
                for m in models},
        }

    def collect(self):
        packages = [_archive({tables.PROBE_CSV: self.probes}), _archive(self.flows)]
        with patch.object(tables, 'checked', side_effect=packages) as check:
            rows = tables.collect_tables(Path(__file__).parent, self.doc)
        self.assertEqual(len(check.call_args_list), 2)
        self.assertEqual({r['sha256'] for r in rows}, {call.args[2] for call in check.call_args_list})
        return rows

    def test_coverage_units_directions_and_sample_sd(self):
        rows = self.collect()
        idx = {(r['group'], r['method'], r['metric']): r for r in rows}
        self.assertEqual((len(rows), len(idx)), (138, 138))
        keys = set('task group scope method metric score evidence note source sha256 protocol'.split())
        for r in rows:
            self.assertEqual(set(r), keys)
            self.assertIsInstance(r['score'], float)
            self.assertEqual(r['protocol'], 'published_native')
            self.assertLessEqual(len(r['scope']), 52)
            self.assertLessEqual(len(r['note']), 80)
        self.assertIn('TNBC 子集', idx['CentiGraph｜Meyer', '实测标记', '宏 F1 ↑']['scope'])
        self.assertEqual(idx['CentiGraph｜九队列', 'CentiGraph', '宏 F1 ↑']['score'], .1875)
        self.assertEqual(idx['ABD｜CFM', 'SPFlow', '空间 PSD ↓']['score'], .015625)
        self.assertEqual(idx['MBA｜GVFM', 'RPCFlow', '空间 SPD ↓']['score'], .03125)
        self.assertEqual(idx['MED｜GLVFM', 'NicheFlow', '类型 F1 ↑']['score'], .75)
        self.assertIn('样本 SD=1.58113883', idx['MED｜GLVFM', 'NicheFlow', '表达 MAE ↓']['note'])
        groups = {'CentiGraph｜附加探针': 'CentiGraph｜Danenberg', 'CentiGraph｜九队列': 'CentiGraph｜九队列',
                  'MED｜小鼠胚胎发育': 'MED｜GLVFM'}
        old = [r for r in public_rows(self.doc) if r['group'] in groups]
        self.assertEqual(len(old), 15)
        for row in old:
            new = idx[groups[row['group']], row['method'], row['metric']]
            for field in ('task', 'score', 'source', 'evidence'):
                self.assertEqual(row[field], new[field])

    def test_probe_missing_extra_duplicate_inconsistent_or_invalid(self):
        changes = [('n_patients', 8), ('n_cells', 99), ('folds', 4), ('cohort', 'other'),
                   ('macro_f1', 'NaN'), ('macro_f1', 1.1)]
        for change, rows in _corruptions(self.probes, changes):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.probes = rows
                self.collect()

    def test_invalid_non_anchor_runs_and_columns(self):
        key = 'eval_main/SPFlow_CFM_ABD.csv'
        changes = [('run_id', 5), ('test/psd/mean', 'NaN'), ('test/spd/mean', -1),
                   ('test/nn_class/f1', 1.1), ('test/x/mae', 'inf')]
        for change, rows in _corruptions(self.runs, changes):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.flows[key] = rows
                self.collect()
        del self.flows[key]
        with self.assertRaises(ValueError):
            self.collect()

    def test_stale_v2_anchors(self):
        for key, methods in self.doc.items():
            record = next(iter(methods.values()))
            metric, value = next(iter(record.items()))
            with self.subTest(anchor=key), self.assertRaisesRegex(ValueError, 'v2'):
                with patch.dict(record, {metric: value + 1e-12}):
                    self.collect()


if __name__ == '__main__':
    unittest.main()
