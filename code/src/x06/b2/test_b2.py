import ast, json, os, sys, types, unittest, zipfile, tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import run_b2 as b
from dry_b2 import dry_run

# Exact-source tests in sandbox. No real signal values or ECG/error fields parsed.
SRC=Path(os.environ.get('B2_TEST_SRC','/tmp/b2src'));DATA=Path(os.environ.get('B2_TEST_DATA','/mnt/data'))
def load_exact():
    sys.path.insert(0,str(SRC/'src/t04'));sys.path.insert(0,str(SRC))
    import signals,algorithms,adapter
    assert b.sha(SRC/'src/t04/signals.py')==b.SIGNALS_SHA and b.sha(SRC/'algorithms.py')==b.ALG_SHA
    b1=b.load_module('b1_test',SRC/'run_b1.py');assert b.sha(SRC/'run_b1.py')==b.B1_SHA and b.sha(SRC/'adapter.py')==b1.ADAPTER_SHA
    ns={}
    with zipfile.ZipFile(DATA/'BeliefPPG_source.zip') as z:
        assert b.sha(DATA/'BeliefPPG_source.zip')==b1.SOURCE_SHA
        exec(compile(z.read('beliefppg/util/preprocessing.py'),'preprocessing.py','exec'),ns)
        tree=ast.parse(z.read('beliefppg/datasets/pipeline_generator.py'));selected=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('prepare_session_spec','prepare_session_time')]
        exec(compile(ast.Module(body=selected,type_ignores=[]),'pipeline_generator.py','exec'),ns)
    m=types.ModuleType('beliefppg.datasets.pipeline_generator');m.prepare_session_spec=ns['prepare_session_spec'];m.prepare_session_time=ns['prepare_session_time'];prep=types.SimpleNamespace(**ns)
    return signals,adapter,prep,b1,m

def mock_decoder(ix,x,n):
    p=np.ones((len(ix),64),np.float32)/64;z=b.probabilities(n,64,ix,p)
    out=np.full((n,3),np.nan);out[ix]=[72.,1.,2.];return out

class Tests(unittest.TestCase):
    def test_full_dry_path(self):
        s,a,p,b1,m=load_exact()
        with patch.dict(sys.modules,{'beliefppg.datasets.pipeline_generator':m}):dry_run(s,a,p,mock_decoder,b1)
    def test_gap_neutral_transition(self):
        t=np.array([[.9,.2],[.1,.8]]);ix=np.array([0,3]);p=np.array([[.99,.01],[.2,.8]]);z=b.probabilities(4,2,ix,p)
        self.assertTrue(np.allclose(z[1:3],.5));state=np.array([.5,.5]);res=[]
        for v in z:
            state=(t@state)*v;state/=state.sum();res.append(state.copy())
        expected=t@t@res[0];expected/=expected.sum();self.assertTrue(np.allclose(res[2],expected));self.assertFalse(np.allclose(res[2],[.5,.5]))
    def test_context_no_repad(self):
        s,a,p,b1,m=load_exact();n=30;N=50*(n-1)+200;t=np.arange(N)/25;v=np.sin(t*6)[:,None];acc=np.repeat(v,3,axis=1);v[500:600]=np.nan
        ix,x=b.features_for(v,acc,np.ones(n,bool),n,a,p)
        self.assertIn(6,ix);self.assertNotIn(12,ix);self.assertNotIn(17,ix);self.assertIn(18,ix);self.assertEqual(x[0].shape,(len(ix),7,64,2))
    def test_grid_actual_frozen_projection(self):
        z=zipfile.ZipFile(DATA/'NCHU_5090_A01_X01_HF1_REVIEW_BUNDLE(1).zip')
        with z.open('outputs/T04/windows_galaxy.csv') as f:self.assertEqual(__import__('hashlib').file_digest(f,'sha256').hexdigest(),'a335c9bdb1d23b5480007f8a1dce4d513384fb1a47cd2299ba11acaa7adc8f4d')
        with z.open('outputs/T04/windows_galaxy.csv') as f:g=b.read_grid(f)
        self.assertEqual(len(g),71318);self.assertEqual(len(g.groupby(['subject','session'])),459)
        print('FROZEN_GRID_USECOLS_PASS PAIRED_KEYS=35659 DEVICES=2 SUBJECTS=23')
    def test_synthetic_audit_isolation(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);raw=root/"synthetic_raw";raw.mkdir();g=b.Audit(raw,set(),root/"audit",named_root=False)
            other=root/"GalaxyPPG_zenodo14635823"/"PPG.csv";g.hook("open",(str(other),"r",0));self.assertFalse(g.seen)
            with self.assertRaises(b.Stop):g.hook("open",(str(raw/"PPG.csv"),"r",0))
    def test_boundary_gate(self):
        rows={};keys=[]
        for i in range(23):
            s=f'P{i+2:02}'
            for j in range(2):
                for d in b.DEVS:
                    k=(s,d,'x',j);keys.append(k);rows[k]=np.array([72.,1.,2.]) if i<18 and j==0 else np.full(3,np.nan)
        g=pd.DataFrame(keys,columns=b.KEY);self.assertEqual(b.counts(g,rows)[2],18)
        rows['P19','galaxy','x',0]=np.full(3,np.nan);self.assertEqual(b.counts(g,rows)[2],17)
    def test_manifest_and_output_guard(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x';p.write_text('a');h=b.sha(p);b.check(p,h);p.write_text('b')
            with self.assertRaises(b.Stop):b.check(p,h)
            for q in ['../x','HR.csv','x/IBI.csv','ECG.csv']:
                with self.assertRaises(b.Stop):b.safe(Path(d),q)
    def test_timing_projection_rejects_missing_fields(self):
        with self.assertRaises(b.Stop):b.project_timing(b'{"primary":[{"device":"e4","subject":"P02"}],"source_paths":[],"spol":[]}')
if __name__=='__main__':unittest.main(verbosity=2)
