#!/usr/bin/env python3
"""Code-only tests; optional exact-source sandbox test via archives (not shipped)."""
import ast, hashlib, json, os, sys, tempfile, types, unittest, zipfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import run_b1 as b

class Tests(unittest.TestCase):
    def test_sparse_keys_and_head200(self):
        keys=[('S2',i) for i in range(10,210,2)]+[('S3',i) for i in range(50,350,3)]
        self.assertEqual(b.map_head(keys,{'S2':211,'S3':350}),200)
        with self.assertRaises(b.IntegrityError):b.map_head(keys,{'S2':200,'S3':350})
    def test_grid_projection_and_duplicate(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'grid.csv';p.write_text('subject,window_i,HR_ECG,err_bpm\nS2,3,DO_NOT_PARSE,DO_NOT_PARSE\nS2,8,DO_NOT_PARSE,DO_NOT_PARSE\n')
            self.assertEqual(b.read_grid(p,{'S2'},2),[('S2',3),('S2',8)])
            with p.open('a') as f:f.write('S2,3,DO_NOT_PARSE,DO_NOT_PARSE\n')
            with self.assertRaises(b.IntegrityError):b.read_grid(p)
    def test_recording_boundary(self):
        self.assertEqual(b.wrist_windows(np.zeros(64*40),np.zeros((32*40,3))),17)
        self.assertEqual(b.wrist_windows(np.zeros(64*40),np.zeros((32*38,3))),16)
        with self.assertRaises(b.IntegrityError):b.wrist_windows(np.zeros(64),np.zeros((32,3)))
    def test_wrist_only_reader(self):
        import pickle
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'S2.pkl'
            with p.open('wb') as f:pickle.dump({'subject':'S2','signal':{'wrist':{'BVP':np.arange(512),'ACC':np.zeros((256,3))}}},f)
            x,y=b.wrist(p);self.assertEqual(b.wrist_windows(x,y),1)
    def test_locked_manifest_rejects_mutation(self):
        with tempfile.TemporaryDirectory() as d:
            r=Path(d)/'project';r.mkdir(); entries={}
            for i in range(84):
                p=r/f'file{i}';p.write_text(str(i));entries[p.name]=b.sha(p)
            p=r.parent/'Shared_Data/checksums/PPG-DaLiA_UCI495_extracted_manifest.tsv';p.parent.mkdir(parents=True);p.write_text('fixture');entries['../Shared_Data/checksums/'+p.name]=b.sha(p)
            lock=r/'lock.json';lock.write_text(json.dumps(entries));h=b.sha(lock)
            self.assertEqual(b.verify_g2c(r,lock,h),entries)
            (r/'file0').write_text('changed')
            with self.assertRaises(b.IntegrityError):b.verify_g2c(r,lock,h)
            with self.assertRaises(b.IntegrityError):b.verify_g2c(r,lock,'0'*64)
    def test_path_guards(self):
        for name in ('../bad','/tmp/bad','C:/bad','HR.csv','x/IBI.csv','x/GalaxyPPG/a'):
            with self.assertRaises(b.IntegrityError):b.safe(Path.cwd(),name)
    def test_publish_preserves_old_files(self):
        with tempfile.TemporaryDirectory() as d:
            st=Path(d)/'stage';st.mkdir(); x04=Path(d)/'x04';x04.mkdir()
            (st/'a').write_text('unchanged');e={'a':b.sha(st/'a')};(st/'SHA256SUMS.txt').write_text(f"{e['a']}  a\n")
            (x04/'x').write_text('unchanged');xh={'x':b.sha(x04/'x')}
            keys=[('S2',3),('S2',8)];rows={k:(1.,2.,3.) for k in keys}
            with patch.multiple(b,ST=st,X04=x04,X04_HASHES=xh,IDS={'S2'}):
                self.assertEqual(b.publish(e,keys,rows),{'S2':2});self.assertEqual(b.sha(st/'a'),e['a']);self.assertEqual(b.read_grid(st/b.OUT),keys);self.assertEqual(len(b.parse_sums(st/'SHA256SUMS.txt')),2)
                with self.assertRaises(b.IntegrityError):b.publish(e,keys,rows)
    def test_exact_adapter_source(self):
        # On PC, source modules are imported by the runtime synthetic gate. In sandbox,
        # execute the actual two pure NumPy/SciPy preprocessing functions from their AST.
        source=os.environ.get('B1_TEST_SOURCE_ZIP');adapter=os.environ.get('B1_TEST_ADAPTER_ZIP')
        if not source or not adapter:self.skipTest('Exact upstream preprocessing test requires source archives; PC synthetic GPU gate is separate')
        with zipfile.ZipFile(source) as z:
            self.assertEqual(b.sha(source),b.SOURCE_SHA)
            ns={'np':np};exec(compile(z.read('beliefppg/util/preprocessing.py'),'upstream_preprocessing.py','exec'),ns)
            tree=ast.parse(z.read('beliefppg/datasets/pipeline_generator.py'));selected=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('prepare_session_spec','prepare_session_time')]
            self.assertEqual(len(selected),2);exec(compile(ast.Module(body=selected,type_ignores=[]),'upstream_pipeline_generator.py','exec'),ns)
        with zipfile.ZipFile(adapter) as z:raw=z.read('adapter.py')
        self.assertEqual(hashlib.sha256(raw).hexdigest(),b.ADAPTER_SHA)
        a=types.ModuleType('test_adapter');exec(compile(raw,'adapter.py','exec'),a.__dict__)
        m=types.ModuleType('beliefppg.datasets.pipeline_generator');m.prepare_session_spec=ns['prepare_session_spec'];m.prepare_session_time=ns['prepare_session_time']
        with patch.dict(sys.modules,{'beliefppg.datasets.pipeline_generator':m}):
            t=np.arange(2560)/64;u=np.arange(1280)/32
            for phase in (0.,.7):
                x,n=b.adapt(np.sin(2*np.pi*1.2*t+phase),np.stack([np.sin(2*np.pi*u+j+phase) for j in range(3)],axis=1),a)
                self.assertEqual(n,17);self.assertTrue(np.all(x[0][0]==x[0][0,0]));self.assertTrue(np.array_equal(x[0][6,0],x[0][0,0]));self.assertTrue(np.all(np.isfinite(x[1])))
                self.assertEqual(len(b.select_rows('S2',[0,3,16],np.arange(n),np.arange(n),np.arange(n))),3)

if __name__=='__main__':unittest.main(verbosity=2)
