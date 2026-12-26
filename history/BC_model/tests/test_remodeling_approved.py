import json
import unittest
import numpy as np
from bc_model.remodeling_spatial import analyze_remodeling_spatial
from bc_model.remodeling_report import build_remodeling_report, validate_remodeling_config


class ApprovedRemodelingTests(unittest.TestCase):
    def base(self, **kw):
        args = dict(coordinates=[[0,0],[1,0],[4,0],[10,0],[11,0]], group_ids=['g']*5,
                    unit_kind='cell', coordinate_unit='um', radius_um=1.1,
                    tumor_mask=[1,0,0,1,0], cd8_mask=[0,1,1,0,1],
                    active_mask=[0,1,1,0,0], state_valid=[1,1,1,1,1])
        args.update(kw)
        return analyze_remodeling_spatial(**args)['groups'][0]

    def test_two_denominators_and_unknown(self):
        g = self.base()
        self.assertEqual(g['effective_neighbor_frequency']['value'], .5)
        self.assertEqual(g['active_cd8_near_tumor_fraction']['value'], .5)
        self.assertEqual(g['active_cd8_near_tumor_fraction']['n_denominator'], 2)
        combined = g['known_state_cd8_active_and_near_tumor_fraction']
        self.assertAlmostEqual(combined['value'], 1/3)
        self.assertEqual(combined['n_denominator'], 3)
        self.assertEqual(combined['n_known_inactive_cd8'], 1)
        g = self.base(state_valid=[1,1,0,1,1], active_mask=[0,1,None,0,0])
        self.assertEqual(g['active_cd8_near_tumor_fraction']['value'], 1)
        self.assertEqual(g['active_cd8_near_tumor_fraction']['n_state_unknown_cd8'], 1)
        self.assertEqual(g['active_cd8_near_tumor_fraction']['n_denominator'], 1)

    def test_known_cd8_proximity_unknown_is_not_negative(self):
        result = analyze_remodeling_spatial(coordinates=[[0,0],[1,0],[10,0],[11,0],[20,0]],
            group_ids=['g']*5, unit_kind='cell', coordinate_unit='um', radius_um=1.1,
            tumor_mask=[1,0,0,0,0], cd8_mask=[0,1,1,0,1], valid_mask=[1,1,1,0,1],
            active_mask=[0,1,1,0,None], state_valid=[1,1,1,1,0])
        metric = result['groups'][0]['known_state_cd8_active_and_near_tumor_fraction']
        self.assertEqual(metric['value'], 1)
        self.assertEqual(metric['n_state_known_cd8'], 2)
        self.assertEqual(metric['n_state_unknown_cd8'], 1)
        self.assertEqual(metric['n_unresolved'], 1)
        self.assertEqual(metric['n_denominator'], 1)

    def test_inactive_unknown_proximity_is_known_negative(self):
        result = analyze_remodeling_spatial(coordinates=[[0,0],[.5,0]], group_ids=['g','g'],
            unit_kind='cell', coordinate_unit='um', radius_um=1, valid_mask=[1,0],
            cd8_mask=[1,0], tumor_mask=[0,0], active_mask=[0,0])
        metric = result['groups'][0]['known_state_cd8_active_and_near_tumor_fraction']
        self.assertEqual(metric['value'], 0)
        self.assertEqual(metric['n_denominator'], 1)
        self.assertEqual(metric['n_unresolved'], 0)

    def test_seed_validation_through_report(self):
        raw = {'coordinate_unit':'um','radius_um':1,'min_gene_coverage':1,
               'permutation_count':0,'permutation_seed':'bad', 'annotations':[]}
        with self.assertRaisesRegex(ValueError, 'seed'):
            validate_remodeling_config(raw)
        raw['permutation_seed'] = 42
        config = validate_remodeling_config(raw)
        ann = {'patient_id':'p','sample_id':'s','input_phase':'baseline','annotation_source':'manual',
               'unit_ids':['t','c'],'group_ids':[0,0], 'tumor_definition':'manual','cd8_definition':'manual',
               'tumor_mask':[1,0],'cd8_mask':[0,1]}
        config['annotations'] = [ann]
        report = build_remodeling_report(config, patient_id='p', sample_id='s', unit_kind='cell',
            feature_keys=['A'], gene_sets={'x':['A']}, before=[[0],[1]], before_mask=[[1],[1]],
            coordinates=[[0,0],[.5,0]],group_ids=[0,0],unit_ids=['t','c'])
        metric = report['spatial']['before']['groups'][0]['spatial_permutation_z']
        self.assertEqual(metric['status'], 'unavailable')
        self.assertEqual(metric['seed'], 42)
        with self.assertRaisesRegex(ValueError, 'seed'):
            self.base(permutation_count=0, permutation_seed='bad')

    def test_permutation_ratio_and_zero_variance(self):
        g = self.base(permutation_count=20, permutation_seed=3)
        self.assertAlmostEqual(g['local_background_cd8_enrichment_ratio']['value'], 1 / .6)
        z = g['spatial_permutation_z']
        self.assertEqual(z['status'], 'unavailable') # every non-tumor cell is CD8
        self.assertEqual(z['permutation_sd'], 0)
        self.assertEqual(z['n_permutations'], 20)
        self.assertEqual(g['sibi']['status'], 'unavailable')
        with self.assertRaises(ValueError):
            self.base(permutation_count=1)

    def test_nonzero_permutation_and_group_isolation(self):
        args = dict(coordinates=[[0,0],[1,0],[4,0],[5,0],[0,0],[1,0]],
                    group_ids=['a','a','a','a','b','b'], unit_kind='cell', coordinate_unit='um',
                    radius_um=1.1, tumor_mask=[1,0,0,0,1,0], cd8_mask=[0,1,1,0,0,0],
                    permutation_count=40, permutation_seed=7)
        groups = analyze_remodeling_spatial(**args)['groups']
        z = groups[0]['spatial_permutation_z']
        draws = np.random.default_rng(7)
        null = np.array([draws.permutation([True,True,False])[0] for _ in range(40)], dtype=float)
        self.assertEqual(z['observed'], 1)
        self.assertAlmostEqual(z['permutation_mean'], null.mean())
        self.assertAlmostEqual(z['value'], (1-null.mean())/null.std())
        self.assertEqual(groups[1]['spatial_permutation_z']['status'], 'unavailable')
        isolated = {k: (v[:4] if k in ('coordinates','group_ids','tumor_mask','cd8_mask') else v) for k,v in args.items()}
        self.assertEqual(z['value'], analyze_remodeling_spatial(**isolated)['groups'][0]['spatial_permutation_z']['value'])

    def test_density_and_boundary(self):
        g = self.base(region_labels=['core','core','stroma','core','stroma'],
                      region_areas_um2={'g': {'core': 10, 'stroma': 20}},
                      tumor_polygons={'g': [[-2,-2],[2,-2],[2,2],[-2,2]]})
        density = g['core_stroma_cd8_density_ratio']
        self.assertAlmostEqual(density['core_immune_density_per_um2'], .1)
        self.assertAlmostEqual(density['stroma_immune_density_per_um2'], .1)
        self.assertAlmostEqual(density['value'], 1)
        d = g['immune_exclusion_distance_um']
        self.assertEqual((d['n_inside_excluding_boundary'], d['n_outside']), (1,2))
        self.assertEqual(d['inside_median_um'], 1)
        self.assertEqual(d['outside_median_um'], 5.5)
        g = self.base(region_labels=['core','core','other','core','other'],
                      region_areas_um2={'g': {'core': 10, 'stroma': 20}})
        density = g['core_stroma_cd8_density_ratio']
        self.assertEqual(density['status'], 'unavailable')
        self.assertEqual(density['stroma_immune_density_per_um2'], 0)
        self.assertEqual(density['core_immune_density_per_um2'], .1)

    def test_report_external_only_and_no_coordinates(self):
        annotation = {'patient_id':'p','sample_id':'s','input_phase':'baseline','annotation_source':'manual',
                      'unit_ids':['t','c'],'group_ids':[0,0], 'tumor_definition':'manual', 'cd8_definition':'manual',
                      'tumor_mask':[1,0], 'cd8_mask':[0,1], 'active_mask':[0,1]}
        config = validate_remodeling_config({'coordinate_unit':'um','radius_um':2,'min_gene_coverage':1,
                  'cytotoxic_threshold':1,'exhaustion_threshold':1,'annotations':[annotation],
                  'permutation_count':10,'permutation_seed':2})
        args = dict(patient_id='p', sample_id='s', unit_kind='cell', feature_keys=['C','E'],
                    gene_sets={'cytotoxicity':['C'],'exhaustion':['E']}, before=[[0,0],[3,0]],
                    before_mask=[[1,1],[1,1]], group_ids=[0,0], unit_ids=['t','c'])
        report = build_remodeling_report(config, coordinates=[[0,0],[1,0]], **args)
        self.assertEqual(report['functional']['before']['active_nonexhausted']['status'],'unavailable')
        spatial = report['spatial']['before']
        self.assertEqual(spatial['patient_id'], 'p')
        self.assertEqual(spatial['groups'][0]['active_cd8_near_tumor_fraction']['value'], 1)
        self.assertEqual(spatial['groups'][0]['known_state_cd8_active_and_near_tumor_fraction']['value'], 1)
        self.assertEqual(spatial['groups'][0]['spatial_permutation_z']['n_permutations'], 10)
        self.assertEqual(build_remodeling_report(config, coordinates=None, **args)['spatial']['before']['status'], 'unavailable')
        json.dumps(report, allow_nan=False)

    def test_density_only_sets_global_status(self):
        result = analyze_remodeling_spatial(coordinates=[[0,0],[1,0]], group_ids=['g','g'], unit_kind='cell',
            coordinate_unit='um', radius_um=1, cd8_mask=[1,1], region_labels=['core','stroma'],
            region_areas_um2={'g': {'core':1,'stroma':1}})
        self.assertEqual(result['groups'][0]['core_stroma_cd8_density_ratio']['value'], 1)
        self.assertEqual(result['status'], 'partial')

    def test_strictly_outside_distance_and_only_inside(self):
        polygon = {'g': [[-2,-2],[2,-2],[2,2],[-2,2]]}
        g = self.base(tumor_polygons=polygon)
        self.assertEqual(g['cd8_outside_tumor_boundary_distance_um']['value'], 5.5)
        self.assertEqual(g['cd8_outside_tumor_boundary_distance_um']['n_outside'], 2)
        self.assertNotEqual(g['immune_exclusion_distance_um']['value'], 5.5)
        g = self.base(tumor_polygons=polygon, cd8_mask=[0,1,0,0,0])
        self.assertEqual(g['cd8_outside_tumor_boundary_distance_um']['status'], 'unavailable')
        self.assertEqual(g['cd8_outside_tumor_boundary_distance_um']['n_outside'], 0)

    def test_group_programs_use_rna_coverage_not_external_state(self):
        ann = {'patient_id':'p','sample_id':'s','input_phase':'baseline','annotation_source':'manual',
               'unit_ids':['t','a','u','b'],'group_ids':[0,0,0,1], 'cd8_definition':'manual',
               'cd8_mask':[0,1,1,1], 'state_valid':[1,1,0,1]}
        config = validate_remodeling_config({'coordinate_unit':'um','radius_um':2,'min_gene_coverage':1,
                    'cytotoxic_threshold':5, 'annotations':[ann]})
        args = dict(patient_id='p',sample_id='s',unit_kind='cell',feature_keys=['C','E'],
                    gene_sets={'cytotoxicity':['C'],'exhaustion':['E']}, before=[[100,0],[2,1],[99,99],[8,3]],
                    before_mask=[[1,1]]*4, group_ids=[0,0,0,1], unit_ids=['t','a','u','b'])
        report = build_remodeling_report(config, **args)
        stage = report['functional']['before']
        self.assertEqual(stage['gene_sets']['cytotoxicity']['mean_score_scope'], 'all available input units; not CD8-specific')
        groups = stage['cd8_group_programs']['groups']
        self.assertAlmostEqual(groups[0]['gene_sets']['cytotoxicity']['mean_score'], 50.5)
        self.assertNotEqual(groups[0]['gene_sets']['cytotoxicity']['mean_score'], stage['gene_sets']['cytotoxicity']['mean_score'])
        self.assertEqual(groups[0]['n_state_unknown_cd8'], 1)
        self.assertEqual(groups[1]['gene_sets']['cytotoxicity']['mean_score'], 8)
        self.assertEqual(report['functional']['rna_activity_thresholds']['status'], 'not_applied')
        self.assertEqual(report['spatial']['before']['status'], 'unavailable')
        del ann['state_valid']
        without_state = build_remodeling_report(config, **args)['functional']['before']['cd8_group_programs']
        self.assertEqual(without_state['status'], 'available')
        self.assertAlmostEqual(without_state['groups'][0]['gene_sets']['cytotoxicity']['mean_score'], 50.5)
        self.assertIsNone(without_state['groups'][0]['n_state_unknown_cd8'])

    def test_group_program_coverage_is_for_scored_cd8(self):
        ann = {'patient_id':'p','sample_id':'s','input_phase':'baseline','annotation_source':'manual',
               'unit_ids':['a','b','c','t'], 'group_ids':[0,0,1,0], 'cd8_definition':'manual',
               'cd8_mask':[1,1,1,0]}
        config = validate_remodeling_config({'coordinate_unit':'um','radius_um':2,'min_gene_coverage':.5,
                                            'annotations':[ann]})
        report = build_remodeling_report(config, patient_id='p',sample_id='s',unit_kind='cell',
            feature_keys=['A','B'],gene_sets={'cytotoxicity':['A','B']},
            before=[[2,0],[2,4],[0,0],[100,100]], before_mask=[[1,0],[1,1],[0,0],[1,1]],
            group_ids=[0,0,1,0],unit_ids=['a','b','c','t'])
        groups = report['functional']['before']['cd8_group_programs']['groups']
        first = groups[0]['gene_sets']['cytotoxicity']
        self.assertEqual(first['mean_score'], 2.5)
        self.assertEqual(first['coverage_min'], .5)
        self.assertEqual(first['coverage_max'], 1.)
        self.assertEqual(first['matched_feature_ids'], ['A','B'])
        second = groups[1]['gene_sets']['cytotoxicity']
        self.assertIsNone(second['mean_score'])
        self.assertIsNone(second['coverage_min'])
        self.assertIsNone(second['coverage_max'])

    def test_window_coverage_group_isolation_and_unknown(self):
        args = dict(coordinates=[[0,0],[1,0],[10,0],[20,0],[21,0],[0,0],[1,0]],
            group_ids=[0,0,0,0,0,1,1], unit_kind='cell', coordinate_unit='um', radius_um=1.1,
            tumor_mask=[1,0,1,1,0,1,0], cd8_mask=[0,1,0,0,0,0,1],
            valid_mask=[1,1,1,1,0,1,1], active_mask=[0,1,0,0,0,0,0],
            window_ids=['a','d','b','c',None,'a',None], low_coverage_threshold=.5,
            min_tumor_centers=1, window_boundary_note='Synthetic equal-size windows; no hole exclusions')
        groups = analyze_remodeling_spatial(**args)['groups']
        metric = groups[0]['coverage_window_iqr']
        self.assertEqual(metric['value'], .5)
        self.assertEqual(metric['low_coverage_window_fraction'], .5)
        self.assertEqual((metric['n_windows_total'],metric['n_windows_included'],metric['n_windows_excluded']), (4,2,2))
        by_id = {item['window_id']: item for item in metric['windows']}
        self.assertEqual(by_id['c']['n_unresolved_centers'], 1)
        self.assertIsNone(by_id['c']['coverage'])
        self.assertEqual(by_id['d']['n_tumor_centers'], 0)
        self.assertEqual(metric['center_weighted_coverage'], .5)
        other = groups[1]['coverage_window_iqr']
        self.assertEqual(other['windows'][0]['coverage'], 0)
        self.assertEqual(other['low_coverage_window_fraction'], 1)
        for missing in ('window_ids','low_coverage_threshold','min_tumor_centers','window_boundary_note','active_mask'):
            candidate = dict(args)
            candidate.pop(missing)
            self.assertEqual(analyze_remodeling_spatial(**candidate)['groups'][0]['coverage_window_iqr']['status'],'unavailable')
        candidate = dict(args, unit_kind='spot')
        self.assertEqual(analyze_remodeling_spatial(**candidate)['groups'][0]['coverage_window_iqr']['status'],'unavailable')

    def test_thousand_single_center_windows_preserve_order_and_exclusions(self):
        n = 1000
        result = analyze_remodeling_spatial(
            coordinates=[[3*i, 0] for i in range(n + 2)], group_ids=['g']*(n + 2),
            unit_kind='cell', coordinate_unit='um', radius_um=1,
            tumor_mask=[1]*n + [0,1], cd8_mask=[0]*(n + 2), active_mask=[0]*(n + 2),
            window_ids=list(range(n)) + ['empty', None], low_coverage_threshold=.5,
            min_tumor_centers=1, window_boundary_note='Synthetic separated windows')
        metric = result['groups'][0]['coverage_window_iqr']
        self.assertEqual(metric['value'], 0)
        self.assertEqual(metric['n_windows_total'], 1001)
        self.assertEqual(metric['n_windows_included'], 1000)
        self.assertEqual(metric['n_windows_excluded'], 1)
        self.assertEqual(metric['n_unassigned_tumor_centers'], 1)
        self.assertEqual([row['window_id'] for row in metric['windows'][:-1]], list(range(n)))
        self.assertEqual(metric['windows'][-1]['window_id'], 'empty')
        self.assertEqual(metric['windows'][-1]['n_tumor_centers'], 0)
        self.assertEqual(metric['low_coverage_window_fraction'], 1)

    def test_window_report_integration(self):
        ann = {'patient_id':'p','sample_id':'s','input_phase':'baseline','annotation_source':'manual',
               'unit_ids':['t','c'], 'group_ids':[0,0], 'tumor_definition':'manual', 'cd8_definition':'manual',
               'tumor_mask':[1,0], 'cd8_mask':[0,1], 'active_mask':[0,1],
               'window_ids':['w',None], 'window_boundary_note':'Caller-defined region; holes excluded upstream'}
        config = validate_remodeling_config({'coordinate_unit':'um','radius_um':2,'min_gene_coverage':1,
            'low_coverage_threshold':.5, 'min_tumor_centers':1, 'annotations':[ann]})
        report = build_remodeling_report(config, patient_id='p',sample_id='s',unit_kind='cell',
            feature_keys=['A'],gene_sets={'cytotoxicity':['A']},before=[[0],[1]],before_mask=[[1],[1]],
            group_ids=[0,0],unit_ids=['t','c'],coordinates=[[0,0],[1,0]])
        metric = report['spatial']['before']['groups'][0]['coverage_window_iqr']
        self.assertEqual(metric['status'],'available')
        self.assertEqual(metric['windows'][0]['coverage'],1)
        self.assertIn('no automatic', metric['edge_policy'])

    def test_spots(self):
        g=self.base(unit_kind='spot')
        for name in ('active_cd8_near_tumor_fraction','spatial_permutation_z','core_stroma_cd8_density_ratio','sibi'):
            self.assertEqual(g[name]['status'],'unavailable')

if __name__ == '__main__':
    unittest.main()
