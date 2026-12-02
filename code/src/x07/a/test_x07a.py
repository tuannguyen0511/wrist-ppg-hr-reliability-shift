#!/usr/bin/env python3
"""Synthetic data only; actual verified T03 functions, no real source CSV."""
import argparse
import csv
import os
import sys
import tempfile
import unittest
from pathlib import Path
sys.dont_write_bytecode=True
import run_x07a as r
os.environ.update(r.THREAD_ENV)

ALG=None; TMP=None; AUDIT=None

def fixture():
    import numpy as np
    rng=np.random.default_rng(42)
    ids=('S1','S2','S3');n=300;sub=np.repeat(ids,n);x=rng.normal(size=(len(sub),10));x[::9,3]=np.nan;x[:,8]=np.nan
    valid=np.ones(len(sub),bool);missing=np.zeros(len(sub),bool);valid[::23]=False;missing[::31]=True
    u=valid&~missing;err=np.abs(5+2*x[:,0]+x[:,1]);y=(err>5).astype(float);err[~u]=np.nan;y[~u]=np.nan
    d=dict(subject=sub,window_i=np.tile(np.arange(n),3),x=x,err=err,y=y,valid=valid,missing=missing,usable=u,combined=np.full(len(sub),np.nan))
    folds=[dict(held_out=s,train_subjects=[a for a in ids if a!=s],chosen_C=.01,n_train=int((u&(sub!=s)).sum()),n_test=int((u&(sub==s)).sum())) for s in ids]
    return d,folds,ids

class Tests(unittest.TestCase):
    def test_path_blocker(self):
        start=AUDIT.blocked
        for name in ('T04/window.csv','GalaxyPPG/data.csv','WESAD/a','HR.csv','IBI.csv','raw/thing','shared_data/thing'):
            with self.assertRaisesRegex(PermissionError,'FILE_OPEN_BLOCKED'):
                open(TMP/name,'rb')
        with self.assertRaisesRegex(PermissionError,'FILE_OPEN_BLOCKED'):
            os.open(TMP/'t04'/'..'/'synthetic.csv',os.O_RDONLY)
        with self.assertRaisesRegex(PermissionError,'FILE_OPEN_BLOCKED'):
            os.open(TMP/'gAlAxYpPg'/'thing',os.O_RDONLY)
        self.assertEqual(AUDIT.blocked-start,9)
        root=TMP/'NCHU_5090_Research'/r.PROJECT;p=r.OpenAudit(root,'CHECK')
        self.assertEqual(p.check(root/'outputs/T03/windows_dalia.csv','r',0)[0],'INPUT')
        self.assertEqual(p.check(root/'outputs/T03/windows_dalia.csv','w',os.O_WRONLY)[0],'BLOCK')
        self.assertEqual(p.check(root/'outputs/T03/other.csv','r',0)[0],'BLOCK')
        self.assertEqual(p.check(root/'src/x07/a/data.txt','w',os.O_WRONLY)[0],'OWN')
    def test_project_check(self):
        root=TMP/'NCHU_5090_Research'/r.PROJECT;root.mkdir(parents=True,exist_ok=True)
        state=root/'PROJECT_STATE.md';state.write_text(r.PROJECT,encoding='utf8');r.project_check(root)
        state.write_text('NCHU_5090_A02',encoding='utf8')
        with self.assertRaisesRegex(r.Stop,'PROJECT_CONTEXT_MISMATCH: BLOCKED'):r.project_check(root)
        with self.assertRaisesRegex(r.Stop,'PROJECT_CONTEXT_MISMATCH: BLOCKED'):r.project_check(TMP)
    def test_existing_output_refusal(self):
        root=TMP/'guard';root.mkdir();r.output_guard(root)
        (root/r.OUT_REL).mkdir(parents=True)
        with self.assertRaisesRegex(r.Stop,'OUTPUT_EXISTS'):r.output_guard(root)
        root2=TMP/'guard2';root2.mkdir();(root2/r.REPORT_REL).parent.mkdir();(root2/r.REPORT_REL).write_text('fixture')
        with self.assertRaisesRegex(r.Stop,'OUTPUT_EXISTS'):r.output_guard(root2)
    def test_csv_schema_and_nan(self):
        import numpy as np
        p=TMP/'synthetic.csv';fields=['subject','window_i','ecg_valid','ppg_missing','err_bpm','score_COMBINED','y_error_gt5',*r.FEATURE_ORDER]
        with p.open('w',newline='',encoding='utf8') as f:
            w=csv.writer(f);w.writerow(fields);w.writerow(['S1',0,'YES','NO','2.5','0.1','0',*(['NOT_AVAILABLE']+['0.5']*9)]);w.writerow(['S1',1,'NO','YES','NOT_AVAILABLE','NOT_AVAILABLE','NOT_AVAILABLE',*(['']*10)])
        d=r.read_source(p,r.FEATURE_ORDER,ids=('S1',),expected_rows=2)
        self.assertEqual(d['usable'].tolist(),[True,False]);self.assertTrue(np.isnan(d['x'][0,0]));self.assertTrue(np.isnan(d['combined'][1]))
    def test_fold_count_mismatch(self):
        d,f,ids=fixture();m,c=r.fold_masks(d,f,ids);self.assertEqual(len(m),3)
        f[0]['n_test']+=1
        with self.assertRaisesRegex(r.Stop,'SOURCE_REPRODUCTION_FAIL'):r.fold_masks(d,f,ids)
    def test_reproduction_gate_pass_and_failure(self):
        import numpy as np
        d,f,ids=fixture();m,_=r.fold_masks(d,f,ids)
        # Independent direct frozen-function calculation for the synthetic reference.
        for tr,te,c in m:d['combined'][te]=ALG.score_model(ALG.fit_model(d['x'][tr],d['y'][tr].astype(int),c),d['x'][te])
        tau,_=ALG.score_threshold(d['combined'],d['subject'],d['valid'],d['missing'])
        g=r.reproduction(d,m,ALG,tau);self.assertEqual(g['max_abs_oof_diff'],0.)
        with self.assertRaisesRegex(r.Stop,'SOURCE_REPRODUCTION_FAIL'):r.reproduction(d,m,ALG,tau+1e-8)
        i=np.flatnonzero(d['usable'])[0];d['combined'][i]+=1e-7
        with self.assertRaisesRegex(r.Stop,'SOURCE_REPRODUCTION_FAIL'):r.reproduction(d,m,ALG,tau)
        d['combined'][i]=np.nan
        with self.assertRaisesRegex(r.Stop,'SOURCE_REPRODUCTION_FAIL'):r.reproduction(d,m,ALG,tau)
    def test_tied_tau_fallback(self):
        import numpy as np
        sub=np.repeat(['S1','S2'],500);valid=np.ones(1000,bool);missing=np.zeros(1000,bool)
        s=np.r_[np.ones(399),np.zeros(101),np.ones(398),np.zeros(102)]
        d=dict(subject=sub,valid=valid,missing=missing)
        with self.assertRaisesRegex(RuntimeError,'TAU_TOLERANCE_UNREACHABLE'):ALG.score_threshold(s,sub,valid,missing)
        t,c,f,ties=r.lock_tau(s,d,ALG);self.assertTrue(f);self.assertEqual(t,1.);self.assertAlmostEqual(c,.797);self.assertEqual(ties,1)
        with self.assertRaisesRegex(r.Stop,'TAU_FALLBACK_UNREACHABLE'):r.lock_tau(np.zeros(1000),d,ALG)
        d['missing'][:300]=True
        with self.assertRaisesRegex(RuntimeError,'TARGET_COVERAGE_UNREACHABLE_MISSING_HR'):r.lock_tau(s,d,ALG)
    def test_nearest_weighted_bruteforce(self):
        import numpy as np
        from fractions import Fraction
        sub=np.repeat(['S1','S2'],[100,200]);valid=np.ones(300,bool);missing=np.zeros(300,bool)
        s=np.r_[np.ones(79),np.zeros(21),np.ones(160),np.zeros(40)]
        tau,cov,ties=r.nearest_threshold(s,sub,valid,missing)
        masses=[(sum(Fraction(int(np.sum((sub==sid)&(s>=t))),int(np.sum(sub==sid))) for sid in ('S1','S2'))/2,t) for t in (0.,1.,2.)]
        best=min(masses,key=lambda z:abs(z[0]-Fraction(4,5)))
        self.assertEqual(tau,best[1]);self.assertEqual(cov,float(best[0]));self.assertEqual(ties,1)
        # Exact equidistance: two achievable levels at .795 and .805.
        sub=np.repeat(['S1','S2'],100);valid=np.ones(200,bool);missing=np.zeros(200,bool)
        s=np.r_[np.ones(79)*2,np.ones(1),np.zeros(20),np.ones(80)*2,np.ones(1),np.zeros(19)]
        tau,cov,ties=r.nearest_threshold(s,sub,valid,missing)
        self.assertEqual((tau,cov,ties),(2.,.795,2))
    def test_determinism_and_model(self):
        import numpy as np
        import joblib
        d,f,ids=fixture();m,_=r.fold_masks(d,f,ids);a=r.hgb_pass(d,m);b=r.hgb_pass(d,m);r.determinism(a,b)
        self.assertTrue(np.array_equal(np.isnan(a[0]),~d['usable']));self.assertTrue(np.array_equal(np.isnan(a[1]),~d['usable']))
        imp,model=a[2];self.assertEqual(imp.strategy,'median');self.assertTrue(imp.keep_empty_features)
        for k,v in r.HGB_KW.items():self.assertEqual(model.get_params()[k],v)
        p=TMP/'synthetic_model.joblib'
        with p.open('xb') as h:joblib.dump({'imputer':imp,'model':model},h,compress=3)
        with p.open('rb') as h:z=joblib.load(h)
        self.assertTrue(np.array_equal(z['model'].predict(z['imputer'].transform(d['x'][d['usable']])),a[1][d['usable']]))
        altered=b[0].copy();altered[d['usable']]+=1e-8
        with self.assertRaisesRegex(r.Stop,'HGB_NONDETERMINISTIC'):r.determinism(a,(altered,b[1],b[2]))
        altered=b[1].copy();altered[d['usable']]+=1e-8
        with self.assertRaisesRegex(r.Stop,'HGB_NONDETERMINISTIC'):r.determinism(a,(b[0],altered,b[2]))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--frozen-source',type=Path,required=True);p.add_argument('--audit-output',type=Path);args=p.parse_args()
    source=args.frozen_source.resolve();folder=Path(__file__).resolve().parent;root=Path.cwd().resolve()
    # On the PC all test fixtures live under this package; sandbox source is separately hash-checked.
    with tempfile.TemporaryDirectory(prefix='synthetic_',dir=folder) as td:
        TMP=Path(td);os.environ.update(TMP=str(TMP),TEMP=str(TMP),TMPDIR=str(TMP));tempfile.tempdir=str(TMP)
        sandbox_runtime=tuple(Path(p) for p in ('/opt/pyvenv-overrides','/opt/pyvenv-libs') if os.name!='nt' and p in sys.path)
        AUDIT=r.OpenAudit(root,'TEST',extra_own=(folder,source),extra_runtime=sandbox_runtime);AUDIT.install()
        ALG=r.load_algorithms(source)
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
        if AUDIT.blocked!=9:
            print('UNEXPECTED_AUDIT_EVENTS', [e for e in AUDIT.events if e[1]=='BLOCK' and not r.OpenAudit.forbidden(e[2])])
            raise RuntimeError('UNEXPECTED_TEST_AUDIT_BLOCK_COUNT')
        if args.audit_output:
            q=args.audit_output.resolve()
            if q.parent!=folder or not q.name.startswith('test_audit_'):raise RuntimeError('TEST_AUDIT_PATH_INVALID')
            r.put_text(q,AUDIT.text())
        AUDIT.active=False
    sys.exit(0 if result.wasSuccessful() else 1)
