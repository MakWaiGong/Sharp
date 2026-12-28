"""Only generated fixtures. No data roots, true patient records or external weights."""
from importlib.util import find_spec
from unittest.mock import patch
import os
import unittest

from data_pipeline.schemas import MatrixView, TissueView
import test_local_api as fixtures


class ExportFixture(unittest.TestCase):
    def setUp(self):
        case = fixtures.LocalAPI()
        self.addCleanup(case.doCleanups)
        case.setUp()
        self.c = case
        self.path = case.data / 'processed/toy/exp01'
        self.path.mkdir(parents=True)
        self.file = self.path / 'observations.h5ad'
        self.args = dict(dataset_id='toy', version=case.version, product_id='exp01')
        self.spec = dict(self.args, schema=1, catalog_sha256=case.cfg['catalog_sha256'],
                         status='approved_research_export', assay='rna', unit='spot', layer='X',
                         value_unit='count', missingness='all_measured', h5ad_sha256='0'*64,
                         spatial=dict(scene_id='slide_A', frame='scan1', length_unit='pixel'))

    def pin(self):
        if self.file.exists():
            self.spec['h5ad_sha256'] = fixtures.digest(self.file.read_bytes())
        digest = fixtures.dump(self.path / 'manifest.json', self.spec)
        self.c.cfg['observation_exports'] = [dict(self.args, sha256=digest)]
        fixtures.dump(self.c.config, self.c.cfg)

    def load(self, **options):
        return self.c.lab.data.read_observation(**{**self.args, **options})


class ExportGrants(ExportFixture):
    def test_distinct_grants_discovery_only_and_bad_selection(self):
        from tools.check_organization import audit

        with self.assertRaisesRegex(ValueError, 'grant'):
            self.load()  # fixture already has a v1 training view
        self.pin()
        for change in [dict(product_id='../exp01'), dict(version='old'), dict(dataset_id='toy_alias')]:
            with self.assertRaises(ValueError):
                self.load(**change)
        self.c.cfg['organization_seal_sha256'] = '0'*64
        fixtures.dump(self.c.config, self.c.cfg)
        with self.assertRaisesRegex(ValueError, 'grant'):
            self.load()
        with self.assertRaisesRegex(ValueError, 'discovery-only'):
            audit(dict(self.c.cfg, views=[]))

    def test_restricted_or_incomplete_before_file_access(self):
        for change in [dict(scope='restricted'), dict(status='incomplete')]:
            self.c.study.update(scope='breast', status='verified')
            self.c.study.update(change)
            self.c.bind()
            self.args['version'] = self.c.version
            self.pin()
            with self.assertRaisesRegex(ValueError, 'not eligible'):
                self.load()

    def test_manifest_pin_and_identity(self):
        self.pin()
        (self.path/'manifest.json').write_bytes(b'{}')
        with self.assertRaisesRegex(ValueError, 'digest'):
            self.load()
        for field, value in [('product_id','different'), ('version','stale'), ('schema',True),
                             ('catalog_sha256','1'*64), ('status','unverified'), ('raw_path','untrusted')]:
            with patch.dict(self.spec, {field:value}):
                self.pin()
                with self.assertRaisesRegex(ValueError, 'binding'):
                    self.load()


@unittest.skipUnless(find_spec('h5py') and find_spec('numpy'), 'optional H5AD dependencies')
class H5ADTests(ExportFixture):
    def setUp(self):
        super().setUp()
        import h5py
        import numpy as np
        self.h5, self.np = h5py, np

    def write(self, encoding='dense', mask=False):
        np = self.np
        self.spec['missingness'] = 'masked' if mask else 'all_measured'
        with self.h5.File(self.file, 'w') as h:
            h.attrs['encoding-type'] = 'anndata'
            for name, index, labels in [('obs','obs_code',['o1','o2','o3']), ('var','_index',['g1','g2','g3','g4'])]:
                g = h.create_group(name)
                g.attrs.update({'encoding-type':'dataframe','_index':index})
                g.create_dataset(index, data=labels, dtype=self.h5.string_dtype())
            h['obs/clinical'] = [1,0,1]  # must not be surfaced
            h['obsm/spatial'] = [[10,11],[20,21],[30,31]]
            h['layers/counts'] = np.asarray([[1,0,2,0],[0,3,4,0],[0,0,5,6]]) * 10
            if mask:
                h['var/measured'] = [True,True,False,True]
                h['layers/measured_mask'] = [[1,1,1,0],[1,1,1,1],[1,1,1,1]]
            if encoding == 'dense':
                h['X'] = [[1,0,2,0],[0,3,4,0],[0,0,5,6]]
            else:
                g = h.create_group('X')
                g.attrs.update({'encoding-type':encoding, 'shape':(3,4)})
                if encoding == 'csr_matrix':
                    g['data'],g['indices'],g['indptr'] = [1,2,3,4,5,6],[0,2,1,2,2,3],[0,2,4,6]
                else:
                    g['data'],g['indices'],g['indptr'] = [1,3,2,4,5,6],[0,1,0,1,2,2],[0,1,2,5,6]
        self.pin()

    def test_rectangles_masks_coordinates_and_provenance(self):
        for encoding in ['dense','csr_matrix','csc_matrix']:
            with self.subTest(encoding=encoding):
                self.write(encoding, mask=True)
                t = self.load(obs_ids=['o3','o1'], feature_ids=['g4','g3','g1'])
                self.assertIsInstance(t,TissueView)
                m = t.matrix(assay='rna', unit='spot', layer='X')
                self.assertEqual(m.obs_ids, ('o3','o1'))
                self.assertEqual(m.feature_ids, ('g4','g3','g1'))
                self.assertEqual(m.values, ((6,None,0),(None,None,1)))
                self.assertEqual(m.source.h5ad_sha256, self.spec['h5ad_sha256'])
                self.assertEqual(m.source.product_id,'exp01')
                self.assertNotIn('clinical',repr(m))
                self.assertEqual(t.coordinates(unit='spot',frame='scan1',length_unit='pixel'),
                                 (('o3',30,31),('o1',10,11)))
                with self.assertRaises(ValueError):
                    t.coordinates(unit='spot',frame='scan1',length_unit='um')

    def test_unspatial_layer_no_fallback_and_no_cached_grant(self):
        self.spec.update(spatial=None,unit='sample',layer='counts')
        self.write()
        m = self.load(obs_ids=['o2'],feature_ids=['g3','g2'])
        self.assertIsInstance(m,MatrixView)
        self.assertEqual(m.values, ((40,30),))
        self.spec['layer']='missing'
        self.pin()
        with self.assertRaisesRegex(ValueError,'missing or linked'):
            self.load()
        self.c.cfg['observation_exports']=[]
        fixtures.dump(self.c.config,self.c.cfg)
        with self.assertRaisesRegex(ValueError,'grant'):
            self.load()

    def test_wrong_content_and_resource_bounds(self):
        self.write()
        for options in [dict(obs_ids=['o1','o1']),dict(feature_ids=['bad']),dict(obs_ids=[])]:
            with self.assertRaises(ValueError):
                self.load(**options)
        with patch('data_pipeline.adapters.h5ad.MAX_VALUES', 3):
            with self.assertRaisesRegex(ValueError,'select fewer'):
                self.load()
            self.assertEqual(self.load(obs_ids=['o1'], feature_ids=['g1']).scene_id,'slide_A')
        with patch('data_pipeline.adapters.h5ad.MAX_BYTES', 16):
            with self.assertRaisesRegex(ValueError,'large'):
                self.load()
        with self.file.open('ab') as fp:
            fp.write(b'x')
        with self.assertRaisesRegex(ValueError,'digest'):
            self.load()

    def test_corrupt_matrix_or_mask_refused(self):
        for key, pos, value in [('X/indices',0,-1),('X/indices',1,0),('X/indptr',2,1),
                                ('X/data',0,-1),('layers/measured_mask',(0,0),2),('obs/obs_code',1,'o1')]:
            with self.subTest(key=key, pos=pos):
                self.write('csr_matrix',mask=True)
                with self.h5.File(self.file,'r+') as h:
                    h[key][pos]=value
                self.pin()
                with self.assertRaises(ValueError):
                    self.load()
        self.write(mask=True)
        self.spec['missingness']='all_measured'
        self.pin()
        with self.assertRaisesRegex(ValueError,'missingness'):
            self.load()

    def test_no_hdf5_redirects(self):
        for link in [self.h5.ExternalLink('other.h5ad','X'), self.h5.SoftLink('/layers/counts')]:
            self.write()
            with self.h5.File(self.file,'r+') as h:
                del h['X']
                h['X']=link
            self.pin()
            with self.assertRaisesRegex(ValueError,'missing or linked'):
                self.load()

    def test_malformed_or_absent_spatial_metadata(self):
        self.write()
        for field, value in [('unit','sample'),('unit','guess'),('spatial',{}),('layer','measured_mask')]:
            with patch.dict(self.spec, {field:value}):
                self.pin()
                with self.assertRaises(ValueError):
                    self.load()
        with self.h5.File(self.file,'r+') as h:
            del h['obsm/spatial']
            h['obsm/spatial'] = [[0,1]]
        self.pin()
        with self.assertRaisesRegex(ValueError,'coordinates'):
            self.load()

    def test_missing_value_is_not_a_measured_nan(self):
        self.write(mask=True)
        with self.h5.File(self.file,'r+') as h:
            x = h['X'][:].astype(float)
            x[0,2] = self.np.nan
            del h['X']
            h['X'] = x
        self.pin()
        self.assertIsNone(self.load().matrix(assay='rna',unit='spot',layer='X').values[0][2])
        with self.h5.File(self.file,'r+') as h:
            h['X'][0,1] = self.np.nan
        self.pin()
        with self.assertRaisesRegex(ValueError,'nonfinite'):
            self.load()

    @unittest.skipUnless(find_spec('anndata') and find_spec('scipy'), 'AnnData integration dependencies')
    def test_real_anndata_writer_roundtrip(self):
        import anndata as ad
        import pandas as pd
        from scipy import sparse
        np = self.np
        source = np.asarray([[0,1,2],[3,4,0],[5,0,6],[7,0,0]], dtype=np.float32)
        for convert in (np.asarray, sparse.csr_matrix, sparse.csc_matrix):
            with self.subTest(encoding=convert.__name__):
                obs = pd.DataFrame(index=pd.Index(['s1','s2','s3','s4'], name='spot_id', dtype=object))
                var = pd.DataFrame({'measured':[True,False,True]},
                                   index=pd.Index(['gene1','gene2','gene3'], dtype=object))
                a = ad.AnnData(X=convert(source), obs=obs, var=var)
                a.layers['counts'] = convert(source * 10)
                a.obsm['spatial'] = np.arange(8).reshape(4,2)
                a.uns['private'] = 500
                a.write_h5ad(self.file, compression='gzip')
                original = ad.read_h5ad(self.file)
                self.spec.update(layer='counts',missingness='masked')
                self.pin()
                t = self.load(obs_ids=['s3','s1'], feature_ids=['gene3','gene1','gene2'])
                m = t.matrix(assay='rna', unit='spot', layer='counts')
                self.assertEqual(m.values, ((60,50,None),(20,0,None)))
                self.assertEqual(m.values[0][0], original.layers['counts'][2,2])
                self.assertEqual(t.coordinates(unit='spot',frame='scan1',length_unit='pixel'),
                                 (('s3',4,5),('s1',0,1)))
                self.assertNotIn('private',repr(m))
                self.assertEqual(fixtures.digest(self.file.read_bytes()),m.source.h5ad_sha256)

    @unittest.skipUnless(os.name=='posix','POSIX file links')
    def test_no_filesystem_redirects(self):
        self.write()
        f = self.file
        real = self.path/'other.h5ad'
        f.rename(real)
        f.symlink_to(real)
        with self.assertRaisesRegex(ValueError,'symbolic'):
            self.load()
        f.unlink()
        os.link(real, f)
        with self.assertRaisesRegex(ValueError,'standalone'):
            self.load()
