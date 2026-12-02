#!/usr/bin/env python3
"""All rows in tests are synthetic. PC tests use the original frozen engine."""
import argparse, contextlib, csv, io, json, os, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
sys.dont_write_bytecode=True
import run_x07b as r
os.environ.update(r.THREAD_ENV)
import numpy as np
import pandas as pd
import joblib
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

# The alternate root is used only when explicitly invoking sandbox tests.
p=argparse.ArgumentParser();p.add_argument('--synthetic-engine-root',type=Path);opt=p.parse_args();engine_root=opt.synthetic_engine_root.resolve() if opt.synthetic_engine_root else Path.cwd().resolve()
sys.pycache_prefix=str(engine_root/r.PACKAGE/'test_cache_no_write')
engine_audit=r.Audit(engine_root,'TEST_ENGINE_IMPORT',True);engine_audit.install()
try:
    CA,ENGINE=r.import_ca(engine_root,synthetic_redacted=opt.synthetic_engine_root is not None)
    DS,DT=r.draws()
finally:engine_audit.active=False
assert engine_audit.blocked==0,[e for e in engine_audit.events if e['category']=='BLOCK']
print('FROZEN_ENGINE_IMPORT_AUDIT_PASS UNEXPECTED_DENIALS=0',flush=True)

def fixture():
    s=[];t=[];rng=np.random.default_rng(123)
    for sid in CA.SIDS:
        for i in range(11):
            s.append(dict(subject=sid,window_i=i,t_start_s=2*i,ecg_valid='YES',ppg_missing='NO',err_bpm=3.,score_COMBINED=.9 if i<9 else .1,**dict(zip(CA.FEATURES,rng.normal(size=10)))))
    for sid in CA.TIDS:
        for i in range(11):
            for dev in ('e4','galaxy'):
                shifts={str(d):[True,70+d*.1,'NONE'] for d in range(-4,5)}
                t.append(dict(subject=sid,device=dev,session='SYNTH',session_index=0,window_i=i,t_start_utc_ms=1000+2000*i,device_present='YES',HR_PPG_welch=72. if dev=='e4' else 75.,score_WELCH_COMBINED=.9 if i<8 else .1,ecg_shift_results_json=json.dumps(shifts),**dict(zip(CA.FEATURES,rng.normal(size=10)))))
    s=pd.DataFrame(s);a,b,*_=CA.target_pair(pd.DataFrame(t));return s,a,b

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s,cls.a,cls.b=fixture();cls.gd=r.GridData(CA,cls.s,cls.a,cls.b,DS,DT)
        cls.combined,_=r.evaluate(CA,ENGINE,cls.gd,cls.gd.combined(),r.TAU_C,'COMBINED',False)
        gold=[]
        for de,dg in r.GRID:
            for ep,vals in [('E1',{'S':100*9/11,'T_E4':100*8/11,'T_GW5':100*8/11}),('E2',{'S':3.,'T_E4':abs(72-(70+de*.1)),'T_GW5':abs(75-(70+dg*.1))})]:
                vals.update({q:vals[a]-vals[b] for q,(a,b) in r.PAIRS.items()})
                for q,v in vals.items():gold.append(dict(scope='ALL',arm='WELCH',method='COMBINED',delta_e4_s=de,delta_gw5_s=dg,endpoint=ep,quantity=q,value=v,ci_low=v,ci_high=v))
        cls.ref=pd.DataFrame(gold);cls.zero=cls.ref[(cls.ref.delta_e4_s==0)&(cls.ref.delta_gw5_s==0)].copy()
    def test_draw_hashes_and_engine(self):
        self.assertEqual(r.digest(DS.tobytes()),r.DRAW_HASHES['source']);self.assertEqual(r.digest(DT.tobytes()),r.DRAW_HASHES['target']);self.assertEqual(len(CA.SIDS),15);self.assertEqual(len(CA.TIDS),23)
        # Real HF6 wrapper, synthetic mixture; expected exact P90 of constant values.
        v=np.array([3.,3.,3.,3.]);s=np.array(['S1','S1','S2','S2']);sel=np.array([True,True,False,False]);ids=['S1','S2'];d=np.array([[0,0],[1,1],[1,0],[0,1]])
        b,z=CA.partitioned_idmap(ENGINE[2],v,s,sel,ids,d)
        np.testing.assert_array_equal(b,np.array([3.,np.nan,3.,3.]));np.testing.assert_array_equal(z,[False,True,False,False]);print('SYNTHETIC_REAL_HF6_MIXED_PASS',flush=True)
    def test_path_blocker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();audit=r.Audit(root,'TEST',True);audit.install()
            try:
                for f in ['GalaxyPPG/a','WESAD/a','raw/a','extracted/a','Shared_Data/a','HR.csv','IBI.csv',*sorted(r.WINDOWS)]:
                    with self.assertRaises(PermissionError):open(root/f,'rb')
                self.assertEqual(audit.blocked,10)
                self.assertEqual(r.Audit(root,'TEST').classify(root/'outputs/T04/windows_galaxy.csv','r',0)[0],'INPUT')
                self.assertEqual(r.Audit(root,'TEST').classify(root/'outputs/T04/windows_galaxy.csv','w',0)[0],'BLOCK')
                self.assertEqual(r.Audit(root,'TEST').classify(root/'outputs/T04/not_allowed.csv','r',0)[0],'BLOCK')
            finally:audit.active=False
    def test_existing_output_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();(root/r.OUT).mkdir(parents=True)
            with self.assertRaisesRegex(r.Stop,'OUTPUT_EXISTS'):r.output_guard(root)
            (root/r.OUT).rmdir();(root/r.REPORT).parent.mkdir();(root/r.REPORT).touch()
            with self.assertRaisesRegex(r.Stop,'OUTPUT_EXISTS'):r.output_guard(root)
    def test_project_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'NCHU_5090_Research'/r.PROJECT;root.mkdir(parents=True);(root/'PROJECT_STATE.md').write_text(r.PROJECT);r.project_guard(root)
            (root/'PROJECT_STATE.md').write_text('OTHER_PROJECT')
            with self.assertRaisesRegex(r.Stop,'PROJECT_CONTEXT_MISMATCH'):r.project_guard(root)
    def test_bad_authorization_or_lock_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/r.AUTH).parent.mkdir();(root/r.AUTH).write_text('{}');(root/r.LOCK).write_text('{}')
            with self.assertRaisesRegex(r.Stop,'HASH_FAIL.*AUTHORIZATION'):r.authorization(root)
            with patch.object(r,'AUTH_SHA',r.sha(root/r.AUTH)):
                with self.assertRaisesRegex(r.Stop,'HASH_FAIL.*G2D_LOCKS'):r.authorization(root)
    def test_regression_stops_before_hgb(self):
        ok=r.regression(CA,self.combined,self.ref,self.zero);self.assertTrue(ok['gate_pass']);self.assertEqual(ok['grid']['within_tolerance'],2916);self.assertEqual(ok['zero']['within_tolerance'],36)
        bad=self.ref.copy();bad.loc[0,'ci_low']+=1e-7;gate=r.regression(CA,self.combined,bad,self.zero);self.assertFalse(gate['gate_pass'])
        called=[]
        with self.assertRaises(r.RegressionFail):r.gated(gate,lambda:called.append('HGB_LOADED'))
        self.assertEqual(called,[])
        z=self.zero.copy();z.loc[z.index[0],'value']+=1e-7;self.assertFalse(r.regression(CA,self.combined,self.ref,z)['gate_pass']);print('SYNTHETIC_REGRESSION_2916_PLUS_36_AND_STOP_BEFORE_HGB_PASS',flush=True)
    def test_flags_boundaries(self):
        for th in (10.,2.):
            a=np.full(81,th);lo=a/2;hi=a*2
            self.assertEqual(r.flags(a,lo,hi,th),('YES','YES',1));self.assertEqual(r.flags(-a,-hi,-lo,th),('YES','YES',-1))
            low=lo.copy();low[0]=0;self.assertEqual(r.flags(a,low,hi,th),('NO','NO',0))
            b=a.copy();b[0]=-th;self.assertEqual(r.flags(b,lo,hi,th),('NO','NO',0))
            b=a.copy();b[0]=np.nextafter(th,0);self.assertEqual(r.flags(b,lo,hi,th),('YES','NO',1))
            b=a.copy();b[0]=np.nan;self.assertEqual(r.flags(b,lo,hi,th),('NO','NO',0))
    def test_one_to_one_join_failure(self):
        a=pd.DataFrame({'subject':['S1','S2'],'window_i':[0,0]});b=a.assign(score_HGB_ERR=-1.0)
        self.assertEqual(len(CA.join(a,b,CA.SK)),2)
        with self.assertRaises(Exception):CA.join(a,pd.concat([b,b.iloc[:1]]),CA.SK)
        with self.assertRaises(Exception):CA.join(a,b.iloc[:1],CA.SK)
    def test_end_to_end_synthetic(self):
        # Only fixture features, labels and scores are used to create a synthetic model.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/r.OOF).parent.mkdir(parents=True);sp=root/'outputs/T03/windows_dalia.csv';sp.parent.mkdir(parents=True)
            self.s.to_csv(sp,index=False,float_format='%.17g');x=r.source_exact(root,CA,self.s)
            imp=SimpleImputer(strategy='median',keep_empty_features=True);xx=imp.fit_transform(x)
            model=HistGradientBoostingRegressor(loss='squared_error',learning_rate=.05,max_iter=300,max_leaf_nodes=31,min_samples_leaf=20,l2_regularization=1.,early_stopping=False,random_state=42).fit(xx,np.log1p(np.arange(len(x))%5+1.))
            pred=model.predict(xx);cfg={'feature_order':CA.FEATURES,'estimator_params':model.get_params(),'imputer_params':dict(imp.get_params(),missing_values='NaN'),'final_prediction_hash_format':'all source rows in original CSV order; raw regressor predictions on usable rows, canonical NaN otherwise; little-endian float64 C-order bytes','final_model_predictions_sha256':r.digest(np.asarray(pred,dtype='<f8').tobytes(order='C')),'tau':-2.,'subject_weighted_coverage':.8,'fallback_used':False}
            joblib.dump({'imputer':imp,'model':model},root/r.MODEL,compress=3)
            oo=self.s[CA.SK].copy();oo['score_HGB_ERR']=np.where(self.s.window_i<9,-1.0,-3.0);oo.to_csv(root/r.OOF,index=False)
            gate=r.regression(CA,self.combined,self.ref,self.zero)
            with patch.dict(r.G2D_HASHES,{r.OOF:r.sha(root/r.OOF)}):
                sc=r.gated(gate,lambda:r.load_hgb(root,CA,self.gd,cfg,r.sha(root/r.MODEL)))
            np.testing.assert_array_equal(sc['S'],oo.score_HGB_ERR.to_numpy());self.assertFalse(np.array_equal(sc['S'],-pred))
            hg,hr=r.evaluate(CA,ENGINE,self.gd,sc,cfg['tau'],'HGB_ERR');cr=r.retained_grid(CA,ENGINE,self.gd,self.gd.combined(),r.TAU_C,'COMBINED',self.combined)
            d=r.difference(hg,self.combined);allrows=pd.DataFrame(list(r.records(CA,hg,'HGB_ERR'))+list(r.records(CA,self.combined,'COMBINED'))+list(r.records(CA,d,'L')));zero=allrows[(allrows.delta_e4_s==0)&(allrows.delta_gw5_s==0)];ret=pd.DataFrame(hr+cr);fl=r.decision_rows(allrows);fd=pd.DataFrame(fl)
            self.assertEqual((len(allrows),len(zero),len(ret),len(fd)),(2916,36,486,12));self.assertTrue(ret.metric.eq('P90_AT_TAU').all());self.assertTrue(allrows.analysis_class.eq(r.LABEL).all())
            # Verify same-draw subtraction, not separate-CI subtraction.
            for k in d:
                for q in d[k]:np.testing.assert_array_equal(d[k][q][1],hg[k][q][1]-self.combined[k][q][1])
            report=r.report_text(allrows,fd,zero,ret,cfg,gate,r.primary(fl));self.assertIn('not a reproduction of or comparison with Liang et al.',report)
            p=root/'synthetic_output';p.mkdir();r.put_csv(p/'zero.csv',zero);r.put_csv(p/'ret.csv',ret);r.put(p/'report.md',report)
            with self.assertRaises(FileExistsError):r.put_csv(p/'zero.csv',zero)
            # Exercise the actual runner's stage ordering, publication, audit and manifest.
            # Only the PC-specific preflight and large-table reader are replaced by synthetic fixtures.
            (root/r.PACKAGE).mkdir(parents=True);(root/'reports').mkdir()
            refpath=root/'outputs/T04_HF6/grid_81.csv';refpath.parent.mkdir();self.ref.to_csv(refpath,index=False,float_format='%.17g');self.zero.to_csv(refpath.parent/'endpoints_primary.csv',index=False,float_format='%.17g')
            cfg['versions']=r.versions();hashes={n:r.sha(root/n) for n in (r.MODEL,r.OOF,'outputs/T03/windows_dalia.csv','outputs/T04_HF6/grid_81.csv','outputs/T04_HF6/endpoints_primary.csv')}
            oldcwd=Path.cwd();oldcache=sys.pycache_prefix;stream=io.StringIO()
            try:
                os.chdir(root)
                with patch.object(r,'__file__',str(root/r.PACKAGE/'run_x07b.py')),patch.object(sys,'argv',['run_x07b.py']),patch.object(r,'preflight',return_value=(cfg,hashes,{})),patch.object(r,'package_check',return_value={}),patch.object(r,'import_ca',return_value=(CA,ENGINE)),patch.object(CA,'inputs',return_value=(self.s,self.a,self.b,None,None,None)),patch.dict(r.G2D_HASHES,{r.OOF:hashes[r.OOF],r.MODEL:hashes[r.MODEL]}),contextlib.redirect_stdout(stream):
                    rc=r.main()
                self.assertEqual(rc,0,stream.getvalue())
            finally:os.chdir(oldcwd);sys.pycache_prefix=oldcache
            out=root/r.OUT;man=r.sums(out/'SHA256SUMS.txt');self.assertEqual(len(man),8)
            for n,h in man.items():self.assertEqual(r.sha(out/n),h)
            self.assertEqual(len(pd.read_csv(out/'grid_81.csv')),972);self.assertEqual(len(pd.read_csv(out/'learner_diff_81.csv')),972);self.assertEqual(len(pd.read_csv(out/'endpoints_zero.csv')),36);self.assertEqual(len(pd.read_csv(out/'retained_at_tau_81.csv')),486);self.assertEqual(len(pd.read_csv(out/'decision_flags.csv')),12)
            audit=[json.loads(line) for line in (out/'FILE_OPEN_AUDIT.txt').read_text().splitlines()];self.assertFalse(any(e['category']=='BLOCK' for e in audit));self.assertTrue(r.present(root/r.REPORT))
            print('SYNTHETIC_END_TO_END_81_GRID_36_ZERO_486_RETAINED_12_FLAGS_PASS',flush=True)
            print('SYNTHETIC_ACTUAL_RUNNER_PUBLISH_AUDIT_8_HASHES_PASS',flush=True)
    def test_empty_retained_no_performance_stop(self):
        args=self.gd.args(self.gd.combined(),1000,0,0)['S'];p=CA.point(ENGINE,args);ret=r.retained(CA,ENGINE,args,p,'S','SYNTHETIC',0,0)
        self.assertEqual(ret['n_retained'],0);self.assertEqual(ret['coverage_percent'],0);self.assertTrue(np.isnan(ret['p90_at_tau_bpm']));self.assertEqual(ret['zero_mass_draws'],2000)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        suite=unittest.defaultTestLoader.loadTestsFromTestCase(Tests);res=unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if res.wasSuccessful() else 1)
