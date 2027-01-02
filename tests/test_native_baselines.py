"""Frozen, metadata-only baseline snapshot. Never look up third-party or patient files."""
import csv
from collections import Counter
import io
from pathlib import Path, PurePosixPath
import re
import unittest

from data_pipeline.local import check, fingerprint, mapping, parse, read, token


ROOT = Path(__file__).resolve().parents[1]
PLANS = ROOT / 'experiments/baseline_plans'
NATIVE = ROOT / 'benchmarks/native'
SCOPES = {'complete_default_protocol': 'evaluation', 'internal_input_resource': 'input_only',
          'reference_namespace:GSE193321_WMC_symbols': 'wmc_only'}


def indexed(rows, key):
    result = {}
    for row in rows:
        name = token(row[key])
        check(name not in result, 'duplicate ' + key)
        result[name] = row
    return result


def table(name, key):
    rows = csv.DictReader(io.StringIO(read(PLANS / name).decode('utf-8')), delimiter='\t', strict=True)
    check(rows.fieldnames and len(set(rows.fieldnames)) == len(rows.fieldnames), 'invalid header')
    records = indexed(rows, key)
    check(all(None not in row and None not in row.values() for row in records.values()), 'ragged table')
    return records


def check_plans(retest, links, queue, evidence):
    candidates = set()
    primaries = Counter()
    for name, link in links.items():
        entry, model = link['entry_id'], link['model_id']
        check(entry in retest and model in evidence, 'unknown reference')
        spec = retest[entry]
        check(name == entry + '__' + model and link['benchmark_id'] == 'BENCH_' + entry, 'bad identity')
        check(link['our_run_status'] == 'not_run', 'run claim')
        check(all(link[k] == spec[k] for k in ('dataset_id', 'protocol_id')), 'protocol mismatch')
        if link['role'] == 'primary':
            check(model == spec['primary_baseline'], 'wrong primary')
            primaries[entry] += 1
        if link['role'] in ('primary', 'secondary'):
            candidates.add(name)
    check(primaries == Counter({k: 1 for k in retest}), 'primary coverage')
    check(queue.keys() == candidates, 'queue membership')
    for name, plan in queue.items():
        link = links[name]
        spec = retest[link['entry_id']]
        check(all(plan[k] == link[k] for k in ('entry_id', 'dataset_id', 'protocol_id', 'model_id', 'role')),
              'queue identity')
        check(plan['status'] == 'pending' and plan['execution_authorized'] == 'no'
              and plan['our_run_status'] == 'not_run', 'invalid authority')
        check(plan['scope'] == spec['scope'] == SCOPES.get(spec['source_publication_scope']), 'scope mismatch')
        model = plan['model_id']
        mode = {'ENLIGHT_reference': 'author_provided_predictions_only', 'UCE': 'zero_shot_encode',
                'IMPRES': 'fixed_score'}.get(model, 'fit_or_infer')
        kind = ('protocol_setup_only' if spec['scope'] == 'input_only' else
                'author_reference_only' if model == 'ENLIGHT_reference' else 'retest_candidate')
        check(plan['execution_mode'] == mode and plan['plan_type'] == kind, 'wrong plan type')
        check(plan['priority'] in {'1', '2', '3', '4'}, 'invalid priority')


class NativeBaselines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        registry = mapping(read(ROOT / 'third_party/sources.yaml'))
        cls.snapshot = registry['baseline_snapshot']
        cls.sources = registry['sources']
        cls.evidence = registry['baseline_evidence']
        cls.methods = mapping(read(ROOT / 'methods/registry.yaml'))['methods']
        cls.retest = table('retest.tsv', 'entry_id')
        cls.links = table('links.tsv', 'link_id')
        cls.queue = table('queue.tsv', 'queue_id')

    def test_versions_and_conflicts(self):
        self.assertIs(self.snapshot['execution_authorized'], False)
        self.assertEqual(self.snapshot['our_run_status'], 'not_run')
        self.assertEqual(self.snapshot['license_review'], 'not_reviewed')
        self.assertEqual(self.snapshot['revision'], '7b87affa95a6f15185f878a7dac74676c979e9c1')
        self.assertEqual(len(self.snapshot['sha256']), 7)
        for digest in self.snapshot['sha256'].values():
            fingerprint(digest)
        imported = {k: v for k, v in self.sources.items() if 'snapshot_label' in v}
        self.assertEqual(len(imported), 39)
        self.assertEqual(Counter(v['kind'] for v in self.sources.values() if 'snapshot_label' not in v),
                         {'local_snapshot': 14, 'external_record': 11})
        self.assertEqual(Counter(v['scope'] for v in imported.values()),
                         {'source_entry_reference': 17, 'repository_metadata_only': 22})
        conflicts = {}
        keys = set()
        for name, row in self.sources.items():
            if row['kind'] == 'local_snapshot':
                fingerprint(row['source_sha256'])
                continue
            self.assertIs(row['verified_here'], False)
            origin = row['repo'] or row.get('archive_url') or row['snapshot_label']
            key = (origin.casefold(), row['upstream_revision'], row.get('entry_sha256'))
            self.assertNotIn(key, keys)
            keys.add(key)
            if name in imported:
                self.assertEqual(row['license_review'], 'not_reviewed')
                self.assertIn('license_record', row)
            if 'overlap' in row:
                old = row['overlap']['source_id']
                self.assertIn(old, self.sources)
                self.assertNotEqual(name, old)
                conflicts[old] = row['overlap']['comparison']
        self.assertEqual(conflicts, {**dict.fromkeys(('graphst', 'deepst', 'bayesspace', 'spagcn'),
                                                     'legacy_revision_unknown'),
                                     'cellcharter': 'different_git_revision', 'spacecat': 'entry_digest_only'})
        self.assertEqual(self.sources['cellot']['license_record'], 'BSD-3-Clause')
        self.assertEqual(self.sources['cellcharter']['upstream_revision'], 'be3e7e87de26220491abfa4c374156e95a544ea4')
        self.assertEqual(self.evidence['CellCharter']['source_version'], 'git:636c41d9f1c4904c8a8f3951066abd20faa602e3')

    def test_source_references_are_not_implementations(self):
        self.assertEqual(len(self.evidence), 48)
        self.assertEqual(Counter(v['source_status'] for v in self.evidence.values()),
                         {'present': 45, 'not_located': 3})
        self.assertEqual({k for k, v in self.evidence.items() if v['source_id'] is None},
                         {'ENLIGHT_reference', 'Zhou_cilia_recipe', 'Hatzis_signature',
                          'XGBoost_gene_sets', 'RFC_Seq_RFC16'})
        self.assertEqual({k: v['aliases'] for k, v in self.evidence.items() if 'aliases' in v},
                         {'ComBat': ['ComBat_sva']})
        self.assertEqual({k for k, v in self.evidence.items() if v['source_id'] == 'scvi-tools'},
                         {'scVI', 'scANVI', 'totalVI', 'MultiVI'})
        self.assertEqual(self.evidence['Harmony']['additional_evidence'][0]['source_id'],
                         self.evidence['scIB_metrics']['source_id'])
        self.assertEqual(self.evidence['Harmony']['entry_kind'], 'repository_reference')
        self.assertEqual(sum(v['entry_kind'] == 'repository_reference' for v in self.evidence.values()), 22)
        used = set()
        for ref in self.evidence.values():
            for item in [ref, *ref.get('additional_evidence', [])]:
                self.assertNotIn('entrypoint', item)
                sid, pin = item['source_id'], item['source_version']
                if item['source_status'] == 'not_located':
                    self.assertEqual((sid, pin, item['entry_file']), (None, None, None))
                    continue
                self.assertRegex(pin, r'^(?:git:[0-9a-f]{40}|entry_sha256:[0-9a-f]{64})$')
                if sid is not None:
                    used.add(sid)
                    src = self.sources[sid]
                    expected = ('git:' + src['upstream_revision'] if src['upstream_revision']
                                else 'entry_sha256:' + src['entry_sha256'])
                    self.assertEqual(pin, expected)
                for label in [item['entry_file'], *item.get('metadata_files', [])]:
                    self.assertFalse(PurePosixPath(label).is_absolute())
                    self.assertNotIn('..', PurePosixPath(label).parts)
        self.assertEqual(used, {'cellot'} | {k for k, v in self.sources.items() if 'snapshot_label' in v})
        self.assertEqual({k: v['method_id'] for k, v in self.evidence.items() if 'method_id' in v},
                         {'CellOT': 'cellot'})
        self.assertEqual(self.evidence['CellOT']['source_id'], self.methods['cellot']['source_id'])
        self.assertEqual({k: v['related_method_id'] for k, v in self.evidence.items() if 'related_method_id' in v},
                         {'GraphST': 'graphst', 'CellCharter': 'cellcharter'})
        for name in ('GraphST', 'CellCharter'):
            ref = self.evidence[name]
            self.assertNotEqual(ref['source_id'], self.methods[ref['related_method_id']]['source_id'])
        self.assertEqual(len(self.methods), 10)
        self.assertTrue(all(m['status'] == 'planned' for m in self.methods.values()))
        declared = {k: m['entrypoint'] for k, m in self.methods.items() if m['entrypoint'] is not None}
        self.assertEqual(declared, {'tme_jepa': 'methods.tme_jepa.scripts.train'})
        self.assertTrue((ROOT / 'methods/tme_jepa/scripts/train.py').is_file())

    def test_associations_and_plans(self):
        check_plans(self.retest, self.links, self.queue, self.evidence)
        self.assertEqual((len(self.links), len(self.queue)), (182, 165))
        self.assertEqual({v['model_id'] for v in self.links.values()}, set(self.evidence))
        self.assertEqual(len({v['model_id'] for v in self.queue.values()}), 44)
        self.assertEqual(Counter(v['role'] for v in self.links.values()),
                         dict(primary=36, secondary=129, evaluator=13, reference_only=1,
                              paper_reference=2, upstream_reference=1))
        self.assertEqual(Counter(v['plan_type'] for v in self.queue.values()),
                         dict(protocol_setup_only=92, author_reference_only=1, retest_candidate=72))
        self.assertEqual(Counter(v['source_status'] for v in self.queue.values()),
                         dict(pending_scoring_interface=87, pending_baseline_wrapper=68, needs_weights=5,
                              needs_recipe=2, needs_pipeline=2, reference_evaluation_available=1))
        self.assertEqual(self.queue['response_deeppt__ENLIGHT_reference']['plan_type'], 'author_reference_only')
        self.assertNotIn('response_deeppt__DeepPT', self.queue)
        self.assertEqual(self.retest['response_deeppt']['baseline_retest_required'], 'no_for_provided_reference')
        self.assertEqual(sum(r['baseline_retest_required']=='yes_for_same_protocol_comparison'
                             for r in self.retest.values()), 35)

    def test_reject_changed_scope_approval_or_membership(self):
        key = 'input_tonic_imaging__SpaceCat_LASSO'
        row = self.queue[key]
        for delta in ({'scope': 'evaluation'}, {'status': 'ready'}, {'execution_authorized': 'yes'},
                      {'our_run_status': 'success'}, {'protocol_id': self.retest['response_nsclc_immunotherapy']['protocol_id']},
                      {'plan_type': 'retest_candidate'}, {'model_id': 'ComBat_sva'}):
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                check_plans(self.retest, self.links, {**self.queue, key: {**row, **delta}}, self.evidence)
        for bad in ({k: v for k, v in self.queue.items() if k != key}, {**self.queue, 'response_deeppt__DeepPT': row}):
            with self.assertRaisesRegex(ValueError, 'membership'):
                check_plans(self.retest, self.links, bad, self.evidence)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            indexed([row, row], 'queue_id')

    def test_protocol_scope_and_historical_labels(self):
        self.assertEqual(len(self.retest), 36)
        for name in self.retest:
            self.assertRegex(name, r'^[a-z]+(?:_[a-z]+)+$')
        self.assertEqual(len({v['protocol_id'] for v in self.retest.values()}), 36)
        self.assertEqual({k for k, v in self.retest.items() if v['scope']=='input_only'},
                         {'input_tonic_imaging', 'input_nsclc_geomx', 'input_nsclc_spatial', 'input_pancreas_atlas',
                          'input_islet_diabetes', 'input_bone_marrow', 'input_mouse_hematopoiesis', 'input_healthy_pbmc',
                          'input_blood_dendritic', 'input_neural_atlas', 'input_single_cell_platforms', 'input_monkey_lung',
                          'input_rodent_spleen', 'input_chick_retina', 'input_chick_heart'})
        self.assertEqual({k for k, v in self.retest.items() if v['scope']=='wmc_only'}, {'frozen_embedding_wmc'})
        self.assertEqual(self.retest['cell_type_baron']['protocol_id'], 'T1e_cell_type_annotation_baron_v0.2')
        self.assertEqual(self.retest['perturbation_sciplex']['protocol_id'], 'T2_cellot_ethz_sciplex3_v1')
        self.assertEqual(self.retest['response_deeppt']['protocol_id'], 'T3_enlight_deeppt_predicted_expression_response_v1')
        for path in [ROOT/'third_party/sources.yaml', PLANS/'links.tsv', PLANS/'queue.tsv', PLANS/'retest.tsv']:
            text = read(path).decode('utf-8')
            self.assertNotRegex(text, re.compile(r'(?i)\b(?:zlab|outinglab)\b|(?:^|[\s"\'])(?:/|[a-z]:[\\/])|\\\\'))

    @unittest.skipUnless(NATIVE.exists(), 'standalone worktree: native protocol registry not integrated')
    def test_integrated_protocol_registry(self):
        native = indexed(parse(read(NATIVE/'registry.json'))['entries'], 'entry_id')
        self.assertEqual(set(native), set(self.retest))
        for key, spec in self.retest.items():
            entry = native[key]
            for field in ('dataset_id', 'protocol_id', 'scope'):
                self.assertEqual(entry[field], spec[field], (key, field))
            self.assertEqual(entry['task_key'] is None, spec['scope'] == 'input_only', key)
