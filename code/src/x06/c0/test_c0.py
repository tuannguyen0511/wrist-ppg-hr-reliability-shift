"""Synthetic tests. No real subjects/models/outcomes. Exact preprocessing via locked sources."""
import ast, contextlib, io, json, os, pickle, sys, tempfile, types, unittest, zipfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.signal import resample_poly
import run_c0 as c

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root=Path.cwd();p=Path(os.environ.get('C0_TEST_ALG',root/'src/t03/algorithms.py'))
        cls.alg=c.module('test_alg',p,c.ALG)
        p=Path(os.environ.get('C0_TEST_ADAPTER',root/'src/x06/a1gpu/adapter.py'))
        cls.adapter=c.module('test_adapter',p,c.ADAPTER)
        src=Path(os.environ.get('C0_TEST_SOURCE',root/'.x06_tools/BeliefPPG_source.zip'));c.check(src,c.SOURCE)
        with zipfile.ZipFile(src) as z:
            ns={'np':np};exec(compile(z.read('beliefppg/util/preprocessing.py'),'upstream_preprocessing.py','exec'),ns)
            t=ast.parse(z.read('beliefppg/datasets/pipeline_generator.py'));selected=[n for n in t.body if isinstance(n,ast.FunctionDef) and n.name in ('prepare_session_spec','prepare_session_time')]
            assert len(selected)==2;exec(compile(ast.Module(body=selected,type_ignores=[]),'upstream_pipeline_generator.py','exec'),ns)
        m=types.ModuleType('beliefppg.datasets.pipeline_generator');m.prepare_session_spec=ns['prepare_session_spec'];m.prepare_session_time=ns['prepare_session_time']
        cls.prep=m
    @staticmethod
    def sig():
        t=np.arange(64*41)/64;u=np.arange(32*41)/32
        return np.sin(2*np.pi*1.3*t)+.15*np.sin(2*np.pi*17*t),np.stack([np.sin(2*np.pi*u+j) for j in range(3)],1)
    def test_bridge_exact_order(self):
        b,a=self.sig();n=17;m=200+50*(n-1);bb,aa=c.bridge(b,a,n,self.alg)
        np.testing.assert_array_equal(bb,resample_poly(self.alg.resample25(b,64)[:m],64,25))
        np.testing.assert_array_equal(aa,resample_poly(self.alg.resample25(a,32)[:m],32,25,axis=0))
        self.assertEqual(bb.shape,(2560,));self.assertEqual(aa.shape,(1280,3))
        with self.assertRaises(c.Stop):c.bridge(b[:64],a[:32],n,self.alg)
    def test_native_and_bridge_adapter(self):
        b,a=self.sig();n=17
        with patch.dict(sys.modules,{'beliefppg.datasets.pipeline_generator':self.prep}):
            x=c.features(b,a,n,self.alg,self.adapter,False);y=c.features(b,a,n,self.alg,self.adapter,True)
            direct,_=self.adapter.arrays(b,a,np.arange(n)+70,n)
        for z,w in zip(x,direct):np.testing.assert_array_equal(z,w)
        for z in (x,y):
            self.assertEqual(z[0].shape,(n,7,64,2));self.assertEqual(z[1].shape,(n,1280,1))
            self.assertTrue(np.all(z[0][0]==z[0][0,0]));self.assertTrue(np.isfinite(z[1]).all())
        self.assertFalse(np.array_equal(x[1],y[1]))
    def test_equiv_maxdiff(self):
        ref=np.zeros((4,3));a=np.array([[.001,.0001,0],[0,.0002,-.001],[0,0,0],[0,0,0]])
        self.assertEqual(c.equiv(a,ref),{'HR_BELIEF':.001,'ENTROPY':.0002,'STD':.001})
        self.assertTrue(all(v<=c.TOL for v in c.equiv(a,ref).values()));a[0,0]=.0010001
        self.assertGreater(c.equiv(a,ref)['HR_BELIEF'],c.TOL)
    def test_usecols_and_grid(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'grid.csv';p.write_text('subject,window_i,HR_ECG_bpm,err,score\nS2,1,DO_NOT_PARSE,INVALID,INVALID\nS2,0,DO_NOT_PARSE,INVALID,INVALID\n')
            reader=c.pd.read_csv
            with patch.object(c.pd,'read_csv',wraps=reader) as r:
                self.assertEqual(c.read_grid(p,['S2'],2),[('S2',1),('S2',0)]);self.assertEqual(r.call_args.kwargs['usecols'],['subject','window_i'])
            p.write_text('subject,window_i\nS2,1\nS2,1\n');self.assertRaises(c.Stop,c.read_grid,p,['S2'],2)
    def test_synthetic_full_path_and_stop(self):
        with tempfile.TemporaryDirectory() as d:
            files={};groups={'S1':list(range(17)),'S2':list(range(17))};keys=[(s,i) for s in groups for i in groups[s]]
            b,a=self.sig()
            for s in groups:
                p=Path(d)/(s+'.pkl');files[s]=p
                with p.open('wb') as f:pickle.dump({'signal':{'wrist':{'BVP':b,'ACC':a}}},f)
            calls=[]
            def mock(s,x,n):
                calls.append(s);return (np.full(n,75.),np.full(n,1.),np.full(n,2.))
            ref=np.tile([75.,1.,2.],(17,1))
            with patch.dict(sys.modules,{'beliefppg.datasets.pipeline_generator':self.prep}),contextlib.redirect_stdout(io.StringIO()):
                bad=ref.copy();bad[0,1]+=.01
                with self.assertRaises(c.EquivFail):c.compute(keys,groups,files,self.alg,self.adapter,mock,bad)
                self.assertEqual(calls,['S2']);calls.clear()
                rows=c.compute(keys,groups,files,self.alg,self.adapter,mock,ref)
            self.assertEqual(calls,['S2','S1','S2']);self.assertEqual(set(rows),set(keys));self.assertTrue(all(np.isfinite(v).all() for v in rows.values()))
            print('SYNTHETIC_PATH_PASS MATCHED=34 UNMATCHED=0; RC43_GATE_NO_BRIDGE_PASS',flush=True)
    def test_manifest_and_output_guard(self):
        with tempfile.TemporaryDirectory() as d:
            st=Path(d)/'stage';st.mkdir();(st/'old').write_text('unchanged');entries={'old':c.sha(st/'old')};(st/'SHA256SUMS.txt').write_text(f"{entries['old']}  old\n")
            def parse(p):return {n:h for h,n in (line.split() for line in p.read_text().splitlines())}
            keys=[('S2',0)];rows={keys[0]:(70.,1.,2.)}
            c.publish(st,entries,keys,rows,parse);self.assertEqual(len(parse(st/'SHA256SUMS.txt')),2);self.assertEqual(c.sha(st/'old'),entries['old'])
            with self.assertRaises(c.Stop):c.publish(st,entries,keys,rows,parse)
            (st/'old').write_text('changed')
            with self.assertRaises(c.Stop):c.verify_stage(st,parse(st/'SHA256SUMS.txt'),2)
    def test_amendment_and_target_guards(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);a=p/'C1.md';a.write_text('synthetic amendment')
            with patch.object(c,'AMEND',c.sha(a)):self.assertEqual(c.amendment(p),a)
            with self.assertRaises(c.Stop):c.amendment(p)
            for n in ('../Shared_Data/HR.csv','HR.csv','IBI.csv','GalaxyPPG/PPG.csv','WESAD/S2.pkl'):
                with self.assertRaises(c.Stop):c.safe_stage(p,n)
            self.assertEqual(c.safe_stage(p,'inference/galaxy_belief.csv'),p/'inference/galaxy_belief.csv')
if __name__=='__main__':unittest.main(verbosity=2)
