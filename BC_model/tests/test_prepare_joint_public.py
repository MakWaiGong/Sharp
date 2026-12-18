"""Synthetic contract checks; no real training, hospital access, or performance data."""
import gzip
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import tarfile
import unittest

import h5py
import numpy as np

SPEC = importlib.util.spec_from_file_location('prepare_joint_public', Path(__file__).resolve().parents[1] / 'tools/prepare_joint_public.py')
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


class PublicPreparationTests(unittest.TestCase):
    def catalog(self):
        return {'sources':[{'source_id':'public','role':'public'}, {'source_id':'hospital','role':'sealed_external'}]}

    def test_magic_plain_and_gzip(self):
        for data in (b'a,b\n1,2\n',gzip.compress(b'a,b\n1,2\n')):
            with m.text_magic(io.BytesIO(data)) as text:
                self.assertEqual(text.read(),'a,b\n1,2\n')

    def test_magic_inside_streaming_tar(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'synthetic.tar.gz'
            with tarfile.open(path,'w:gz') as t:
                for name,data in [('plain.csv.gz',b'a,b\n1,2\n'),('real.csv.gz',gzip.compress(b'a,b\n3,4\n'))]:
                    info=tarfile.TarInfo(name);info.size=len(data);t.addfile(info,io.BytesIO(data))
            values=[]
            with tarfile.open(path,'r|gz') as t:
                for member in t:
                    with m.text_magic(t.extractfile(member)) as text:values.append(text.read())
            self.assertEqual(values,['a,b\n1,2\n','a,b\n3,4\n'])

    def test_feature_namespace_not_aliased(self):
        a=m.source_keys('s1',['CD3D','ENSG:1'])
        b=m.source_keys('s2',['CD3D','ENSG:1'])
        self.assertFalse(set(a)&set(b))
        self.assertEqual(m.first_unique(['A','A','B'],2).tolist(),[0,2])
        with self.assertRaises(ValueError):m.source_keys('s',['A','A'])

    def test_mtx_unsorted_coordinates_not_truncated(self):
        text=io.StringIO('%%MatrixMarket matrix coordinate integer general\n% comment\n3 4 4\n3 4 8\n1 1 2\n2 3 9\n3 1 5\n')
        out=m.read_mtx_slice(text,3,4,np.array([0,2]),np.array([0,3]))
        np.testing.assert_array_equal(out,[[2,5],[0,8]])
        self.assertEqual(out.dtype,np.float32)

    def test_mtx_dimension_and_count_fail_closed(self):
        with self.assertRaises(ValueError):
            m.read_mtx_slice(io.StringIO('%%MatrixMarket matrix coordinate integer general\n2 2 1\n1 1 1\n'),3,2,[0],[0])
        with self.assertRaises(ValueError):
            m.read_mtx_slice(io.StringIO('%%MatrixMarket matrix coordinate integer general\n2 2 2\n1 1 1\n'),2,2,[0],[0])

    def test_h5_csr_requested_rows_only(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'synthetic.h5'
            with h5py.File(path,'w') as f:
                x=f.create_group('X');x.attrs['encoding-type']='csr_matrix'
                x['indptr']=[0,2,3,5];x['indices']=[0,2,1,0,2];x['data']=[1.,2.,3.,4.,5.]
            with h5py.File(path,'r') as f:
                np.testing.assert_array_equal(m.h5_matrix_rows(f['X'],[2,0],[2,0]),[[5,4],[2,1]])
                with self.assertRaises(ValueError):m.h5_matrix_rows(f['X'],range(129),[0])

    def evidence(self, patient, cell='c1', hpcr='R', tpcr='R'):
        h={'cell_id':cell,'row_index':0,'cohort':patient,'patient_treatment':patient+'_Base','treatment':'Base','pCR':hpcr}
        t={'index':cell,'Patient_Number':patient,'cohort':patient,'patient_treatment':patient+'_Base','treatment':'Base','pCR':tpcr}
        return h,t

    def test_pcr_unknown_and_ambiguity_not_supervised(self):
        pairs=[self.evidence('Patient01','c1'),self.evidence('Patient53','c2','NR','unknown'),self.evidence('Patient03T1','c3')]
        groups,eligible,blocked,ambiguous=m.pcr_evidence([p[0] for p in pairs],[p[1] for p in pairs])
        self.assertEqual(set(groups),{'Patient01','Patient53','Patient03T1'})
        self.assertEqual(eligible,{'Patient01':'R'})
        self.assertEqual(blocked,{'Patient53'})
        self.assertIn('Patient03T1',ambiguous)

    def test_identity_mismatch_and_duplicate_fail(self):
        h,t=self.evidence('Patient01');t['Patient_Number']='Patient02'
        with self.assertRaises(ValueError):m.pcr_evidence([h],[t])
        h,t=self.evidence('Patient01')
        with self.assertRaises(ValueError):m.pcr_evidence([h],[t,t])

    def test_one_conflict_blocks_whole_patient_endpoint(self):
        p=[self.evidence('Patient01','c1'),self.evidence('Patient01','c2','R','NR')]
        groups,labels,blocked,_=m.pcr_evidence([h for h,t in p],[t for h,t in p])
        self.assertEqual(len(groups['Patient01']),2)
        self.assertNotIn('Patient01',labels)
        self.assertIn('Patient01',blocked)

    def test_exclusive_output_and_no_hospital_payload(self):
        with tempfile.TemporaryDirectory() as temp:
            output=Path(temp)/'new'
            pkg=m.Package(output,self.catalog())
            with self.assertRaises(FileExistsError):m.Package(output,self.catalog())
            with self.assertRaises(ValueError):pkg.add('hospital','s',[[1]],['g'],['u'])
            rid=pkg.add('public','sample',[[2.,3.]],['A','B'],['u'],isolation='public::all',transform='log1p(counts)')
            manifest=pkg.finish()
            obs=manifest['observations'][0]
            self.assertEqual(obs['record_id'],rid)
            self.assertIsNone(obs['patient_key'])
            self.assertEqual(obs['isolation_key'],'public::all')
            with np.load(output/obs['path'],allow_pickle=False) as z:
                np.testing.assert_allclose(z['x'],np.log1p([[2,3]]),rtol=1e-6)
                self.assertEqual(z['feature_mask'].dtype,np.bool_)
                self.assertEqual(z['group_ids'].dtype,np.int64)
                self.assertNotIn('pos',z.files)
            self.assertEqual(obs['file_sha256'],m.sha256(output/obs['path']))
            sealed=[r for r in manifest['source_coverage'] if r['source_id']=='hospital'][0]
            self.assertEqual(sealed['status'],'sealed_external_not_accessed')
            self.assertEqual(sealed['prepared_records'],0)

    def test_append_only_recovery_preserves_first_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            output=Path(temp)/'new';pkg=m.Package(output,self.catalog())
            pkg.add('public','sample1',[[1]],['G'],['u1'],isolation='public::all')
            first=pkg.finish();original=output/'full_manifest.json';old_sha=m.sha256(original)
            payload=output/first['observations'][0]['path'];payload_sha=m.sha256(payload)
            recovered=m.Package.from_manifest(original,self.catalog())
            with self.assertRaises(ValueError):
                recovered.add('public','sample1',[[2]],['G'],['u2'],isolation='public::all')
            recovered.add('public','sample2',[[2]],['G'],['u2'],isolation='public::all')
            complete=recovered.finish('full_manifest_complete.json')
            self.assertEqual(len(complete['observations']),2)
            self.assertEqual(m.sha256(original),old_sha)
            self.assertEqual(m.sha256(payload),payload_sha)
            with self.assertRaises(FileExistsError):m.Package.from_manifest(original,self.catalog())
            with self.assertRaises(ValueError):recovered.finish('../escape.json')

    def test_recovery_rejects_tampered_payload(self):
        with tempfile.TemporaryDirectory() as temp:
            output=Path(temp)/'new';pkg=m.Package(output,self.catalog())
            pkg.add('public','sample1',[[1]],['G'],['u1'],isolation='public::all')
            first=pkg.finish();payload=output/first['observations'][0]['path']
            with payload.open('ab') as f:f.write(b'tampered synthetic fixture')
            with self.assertRaises(ValueError):m.Package.from_manifest(output/'full_manifest.json',self.catalog())

    def test_invalid_values_and_position_claims_fail(self):
        with tempfile.TemporaryDirectory() as temp:
            pkg=m.Package(Path(temp)/'new',self.catalog())
            for x in ([[float('nan')]], [[float('inf')]]):
                with self.assertRaises(ValueError):pkg.add('public','s',x,['g'],['u'])
            with self.assertRaises(ValueError):pkg.add('public','s',[[-1]],['g'],['u'],transform='log1p(counts)')
            with self.assertRaises(ValueError):pkg.add('public','s',[[1]],['g'],['u'],coordinate_unit='pixels')
            with self.assertRaises(ValueError):pkg.add('public','s',[[1]],['g'],['u'],pos=[[1,2]])

    def test_hcc_raw_patient_id_and_cross_organ_mask(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'hcc.h5ad'
            with h5py.File(path,'w') as f:
                f['X']=np.asarray([[1,2],[3,4],[5,6],[7,8]],dtype=np.float32)
                obs=f.create_group('obs')
                obs['patient_id']=[85557,85557,85567,85567]
                strings={
                    'sample_id':['cytassist_70_pre','cytassist_70_post','cytassist_84_pre','cytassist_84_post'],
                    'diagnosis':['Pre','Post','Pre','Post'],
                    'tissue_type':['Liver','Liver','Liver','Lymph_node'],
                    'Response':['Responder']*4,
                    'treatment':['List A','List A','List B','List B'],
                    'index':['s1@a','s2@b','s3@c','s4@d']}
                for k,v in strings.items():obs.create_dataset(k,data=v,dtype=h5py.string_dtype())
                var=f.create_group('var');var.attrs['_index']='_index'
                var.create_dataset('_index',data=['A','B'],dtype=h5py.string_dtype())
                obsm=f.create_group('obsm');obsm['spatial']=np.asarray([[0,0],[1,1],[2,2],[3,3]])
            pkg=m.Package(Path(temp)/'prepared',{'sources':[{'source_id':m.HCC,'role':'public'}]})
            m.prepare_hcc(pkg,path)
            self.assertEqual(len(pkg.obs),4)
            self.assertEqual(len(pkg.endpoints),2)
            self.assertEqual(len(pkg.dist),1)
            self.assertEqual(pkg.dist[0]['patient_key'],m.HCC+'::85557')
            self.assertEqual(pkg.dist[0]['condition_name'],'HCC::ListA')
            self.assertIn(m.HCC+'::85567',{e['patient_key'] for e in pkg.endpoints})
            self.assertTrue(all(e['endpoint_name']=='HCC_source_response' for e in pkg.endpoints))

    def test_clinical_endpoint_cannot_reference_post(self):
        with tempfile.TemporaryDirectory() as temp:
            pkg=m.Package(Path(temp)/'new',self.catalog())
            rid=pkg.add('public','s',[[1]],['g'],['u'],patient='public::p',identity='explicit',phase='post')
            pkg.endpoints.append({'source_id':'public','patient_key':'public::p','baseline_record_ids':[rid]})
            with self.assertRaises(ValueError):pkg.finish()


if __name__=='__main__':
    unittest.main()
