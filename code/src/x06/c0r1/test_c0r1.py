"""Synthetic tests. No real subjects/models/outcomes. Exact preprocessing via locked sources."""
import ast, contextlib, io, json, os, pickle, sys, tempfile, types, unittest, zipfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.signal import resample_poly
import run_c0r1 as c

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
        ref=np.zeros((4,3));a=np.array([[.000001,.0000001,0],[0,.0000002,-.000001],[0,0,0],[0,0,0]])
        self.assertEqual(c.equiv(a,ref),{'HR_BELIEF':.000001,'ENTROPY':.0000002,'STD':.000001})
        self.assertTrue(all(v<=c.TOL for v in c.equiv(a,ref).values()));a[0,0]=.0000010001
        self.assertGreater(c.equiv(a,ref)['HR_BELIEF'],c.TOL)
    def test_usecols_and_grid(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'grid.csv';p.write_text('subject,window_i,HR_ECG_bpm,err,score\nS2,1,DO_NOT_PARSE,INVALID,INVALID\nS2,0,DO_NOT_PARSE,INVALID,INVALID\n')
            reader=c.pd.read_csv
            with patch.object(c.pd,'read_csv',wraps=reader) as r:
                self.assertEqual(c.read_grid(p,['S2'],2),[('S2',1),('S2',0)]);self.assertEqual(r.call_args.kwargs['usecols'],['subject','window_i'])
            p.write_text('subject,window_i\nS2,1\nS2,1\n');self.assertRaises(c.Stop,c.read_grid,p,['S2'],2)
    def test_amendment_and_target_guards(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);a=p/'C1.md';a.write_text('synthetic amendment')
            with patch.object(c,'AMEND',c.sha(a)):self.assertEqual(c.amendment(p),a)
            with self.assertRaises(c.Stop):c.amendment(p)
            for n in ('../Shared_Data/HR.csv','HR.csv','IBI.csv','GalaxyPPG/PPG.csv','WESAD/S2.pkl'):
                with self.assertRaises(c.Stop):c.safe_stage(p,n)
            self.assertEqual(c.safe_stage(p,'inference/galaxy_belief.csv'),p/'inference/galaxy_belief.csv')
    def test_c2_amendment_gate(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);a=p/'C1.md';b=p/'C2.md';a.write_text('c1 synthetic');b.write_text('c2 synthetic')
            h=c.sha(b);self.assertEqual(c.amendment(p,h),b);b.write_text('mutated')
            with self.assertRaises(c.Stop):c.amendment(p,h)
    def fixture(self,p):
        paths={};groups={'S1':list(range(17)),'S2':list(range(17))}
        # Non-sorted input keys must survive output serialization.
        keys=[(s,i) for s in reversed(groups) for i in reversed(groups[s])]
        b,a=self.sig()
        for s in groups:
            f=p/(s+'.pkl');paths[s]=f
            with f.open('wb') as h:pickle.dump({'signal':{'wrist':{'BVP':b,'ACC':a}}},h)
        return keys,groups,paths
    def test_21_draws_and_seed_resets(self):
        with tempfile.TemporaryDirectory() as d:
            keys,groups,paths=self.fixture(Path(d));calls=[];opened=[];summary={}
            def factory(s):
                opened.append(s)
                def draw(x,n,seed):
                    calls.append((s,seed));r=np.random.default_rng(seed);return tuple(r.uniform(1,2,size=n)+j*10 for j in range(3))
                return draw
            with patch.dict(sys.modules,{'beliefppg.datasets.pipeline_generator':self.prep}),contextlib.redirect_stdout(io.StringIO()):
                v,counts=c.compute(keys,groups,paths,self.alg,self.adapter,factory,summary)
            self.assertEqual(opened,['S2','S1','S2']);self.assertEqual(calls,[('S2',c.SEED)]*2+[(s,seed) for s in groups for seed in c.SEEDS]);self.assertEqual(v.shape,(21,34,3))
            self.assertEqual(c.SEEDS,(20261126,*range(1,21)));self.assertEqual(len(counts),21)
            self.assertTrue(all(t=={'MATCHED':34,'UNMATCHED':0,'FINITE_HR':34} for t in counts.values()))
            self.assertEqual(summary['REPRO_MAXDIFF'],dict.fromkeys(c.VALUES,0.0))
            print('SYNTHETIC_21_DRAWS_PASS MATCHED_PER_DRAW=34 UNMATCHED=0 FINITE_PER_DRAW=34 INFERENCE_CALLS=44',flush=True)
    def test_rc43_stops_before_production(self):
        with tempfile.TemporaryDirectory() as d:
            keys,groups,paths=self.fixture(Path(d));calls=[];summary={}
            def factory(s):
                def draw(x,n,seed):
                    calls.append((s,seed));return (np.ones(n)+len(calls)*.000002,np.ones(n),np.ones(n))
                return draw
            with patch.dict(sys.modules,{'beliefppg.datasets.pipeline_generator':self.prep}),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(c.EquivFail):c.compute(keys,groups,paths,self.alg,self.adapter,factory,summary)
            self.assertEqual(calls,[('S2',c.SEED)]*2);self.assertFalse((Path(d)/c.OUT).exists());self.assertFalse((Path(d)/c.MC).exists())
            self.assertGreater(summary['REPRO_MAXDIFF']['HR_BELIEF'],c.TOL)
            print('SYNTHETIC_RC43_GATE_NO_PRODUCTION_PASS',flush=True)
    def test_publication_schema_hash_and_rollback(self):
        with tempfile.TemporaryDirectory() as d:
            st=Path(d)/'stage';st.mkdir();(st/'old').write_text('frozen');entries={'old':c.sha(st/'old')};m=st/'SHA256SUMS.txt';m.write_text(f"{entries['old']}  old\n");old=m.read_bytes()
            def parse(p):return {n:h for h,n in (line.split() for line in p.read_text().splitlines())}
            keys=[('S2',1),('S2',0)];v=np.arange(21*2*3,dtype=float).reshape(21,2,3)
            # Simulate failure during verification after the manifest replacement.
            def fail(p):
                if len(parse(p))==3:raise RuntimeError('synthetic verify error')
                return parse(p)
            with self.assertRaises(RuntimeError):c.publish(st,entries,keys,v,fail)
            self.assertEqual(m.read_bytes(),old);c.guard(st)
            c.publish(st,entries,keys,v,parse);self.assertEqual(len(parse(m)),3);self.assertTrue(m.read_bytes().startswith(old));self.assertEqual(c.sha(st/'old'),entries['old'])
            c.parse_table(st/c.OUT,keys);c.parse_table(st/c.MC,keys,c.SEEDS[1:])
            self.assertEqual(len((st/c.MC).read_text().splitlines()),41)
            with self.assertRaises(c.Stop):c.publish(st,entries,keys,v,parse)
            (st/c.OUT).unlink()
            with self.assertRaises(c.Stop):c.guard(st)
            (st/c.MC).unlink();(st/c.OUT).touch()
            with self.assertRaises(c.Stop):c.guard(st)
            print('SYNTHETIC_PRIMARY_MC_SCHEMA_AND_ATOMIC_ROLLBACK_PASS',flush=True)
    def test_source_safety(self):
        p=Path(c.__file__);tree=ast.parse(p.read_text())
        for node in ast.walk(tree):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute):
                self.assertNotIn(node.func.attr,('fit','fit_layer','train_on_batch','save','save_weights'))
        self.assertNotIn('reference_s2',p.read_text());self.assertNotIn('final_model/',p.read_text())
if __name__=='__main__':unittest.main(verbosity=2)
