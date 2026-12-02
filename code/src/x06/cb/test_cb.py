"""Synthetic tests, no real BeliefPPG predictions accessed."""
import json, os, tempfile, unittest, itertools
from pathlib import Path
import numpy as np
import pandas as pd
import run_cb as b
import run_ca as c
import test_ca as ct

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=Path(os.environ.get('CB_TEST_ROOT',Path.cwd()));a,s,_=c.load_engine(cls.root,with_patch=False);s.bootstrap_p90=lambda *args: (_ for _ in ()).throw(AssertionError('OLD_BOOTSTRAP_CALLED'));cls.engine=(a,s,ct.test_only_idmap)
    def test_final_flags(self):
        p=(True,True,1);n=(True,True,-1);f=(False,False,0);weak=(True,False,1)
        self.assertEqual(b.final_flags(p,n,1),(False,False,0,'PREPROCESSING_DEPENDENT'))
        self.assertEqual(b.final_flags(p,f,1),(False,False,0,'PREPROCESSING_DEPENDENT'))
        self.assertEqual(b.final_flags(p,p,0),(False,False,0,'MC_UNSTABLE'))
        self.assertEqual(b.final_flags(p,p,-1),(False,False,0,'MC_UNSTABLE'))
        self.assertEqual(b.final_flags(f,f,0),(False,False,0,'NO_EVIDENCE'))
        self.assertEqual(b.final_flags(p,weak,1),(True,False,1,'NONE'))
        self.assertEqual(b.final_flags(n,n,-1),(True,True,-1,'NONE'))
        print('SYNTHETIC_FINAL_FLAGS_PASS PREPROCESSING_DEPENDENT MC_UNSTABLE NO_EVIDENCE',flush=True)
    def test_grid_flags(self):
        g=pd.DataFrame(list(itertools.product(b.DELTAS,repeat=2)),columns=['delta_e4_s','delta_gw5_s']);g['value']=10.;g['ci_low']=1.;g['ci_high']=12.
        self.assertEqual(b.grid_flags(g,'E1'),(True,True,1));g.loc[5,'value']=9.99;self.assertEqual(b.grid_flags(g,'E1'),(True,False,1));g.loc[5,['value','ci_low','ci_high']]=[-12,-15,-1];self.assertEqual(b.grid_flags(g,'E1'),(False,False,0));g.loc[5,['value','ci_low','ci_high']]=[10,0,12];self.assertEqual(b.grid_flags(g,'E1'),(False,False,1));g.loc[5,'ci_low']=np.nan;self.assertFalse(b.grid_flags(g,'E1')[0]);print('SYNTHETIC_81_POINT_SIGN_CI_MAGNITUDE_GATES_PASS')
    def test_grid_zero(self):
        z=pd.DataFrame([dict(score=k,endpoint=e,quantity=q,value=2.,ci_low=1.,ci_high=3.,unit='pp' if e=='E1' else 'bpm',status='OK',analysis_class=b.LABEL) for k in c.TAUS for e in ('E1','E2') for q in ['S_NATIVE','S_BRIDGE','T_E4','T_GW5']+b.CONTRASTS]);r=z.iloc[::-1].copy();self.assertTrue(b.gate_zero(z,r)[0]);r.iloc[0,r.columns.get_loc('ci_high')]+=2e-9;self.assertFalse(b.gate_zero(z,r)[0]);r=z.copy();r.loc[0,'value']=np.nan;self.assertFalse(b.gate_zero(z,r)[0]);print('SYNTHETIC_GRID_ZERO_36_ROWS_RC44_BOUNDARY_PASS')
    def frame(self,ids):
        d=pd.DataFrame([(s,i) for s in ids for i in range(10)],columns=c.SK);d['t_start_s']=2*d.window_i;d['HR_ECG']=70.;d['HR_BELIEF']=70.+d.window_i/3;d['ecg_valid']='YES';d['score_BELIEF_COMBINED']=.8;d['score_BELIEF_ENTROPY']=-1.;d['ENTROPY']=1.;d['steady']=np.where(d.window_i<5,'YES','NO');return d
    def test_grid_point_and_mc(self):
        s=self.frame(c.SIDS);t=self.frame(c.TIDS);ds=np.array([np.arange(15),np.arange(15)[::-1]]);dt=np.array([np.arange(23),np.arange(23)[::-1]])
        src={k:{n:c.point(self.engine,b.source_arg(s,k,ds,True)) for n in ['S_NATIVE','S_BRIDGE']} for k in c.TAUS};sh={d:(np.ones(len(t),bool),np.full(len(t),70.+d)) for d in b.DELTAS};hr=c.num(t,'HR_BELIEF');miss=np.zeros(len(t),bool);scores={k:c.num(t,'score_'+k) for k in c.TAUS};tgt={n:(t,hr,miss,scores) for n in ['T_E4','T_GW5']}
        # Exercise real frozen point functions + HF1 wrapper with synthetic idmap double.
        z=b.grid_point(self.engine,src,tgt,c.num(t,'t_start_s'),sh,sh,dt,0,0);self.assertEqual(len(z),36);x=b.grid_point(self.engine,src,tgt,c.num(t,'t_start_s'),sh,sh,dt,-4,4);self.assertTrue(np.array_equal(z[z.quantity=='S_NATIVE'].value,x[x.quantity=='S_NATIVE'].value));self.assertFalse(np.array_equal(z[z.quantity=='T_E4'].value,x[x.quantity=='T_E4'].value));
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);st=p/'outputs/X06_STAGE/inference';st.mkdir(parents=True);base=s.drop(columns=['HR_BELIEF','ENTROPY']);m=pd.concat([s[c.SK+['HR_BELIEF','ENTROPY']].assign(seed=i) for i in range(1,21)],ignore_index=True);m.to_csv(st/'dalia_belief_bridge_mc.csv',index=False);d,ms=b.mc_run(p,self.engine,base,src,z,ds);self.assertEqual(len(d),252);self.assertEqual(len(ms),12);self.assertTrue((ms.finite_draws==21).all())
        print('SYNTHETIC_GRID_POINT_AND_21_DRAW_252_ROWS_PASS')
    def test_b1_main_steady(self):
        s=self.frame(c.SIDS);w=self.frame(b.WIDS);w.HR_BELIEF+=2.;w.score_BELIEF_COMBINED=.7;d,meta=b.b1_tables(self.engine,s,w);self.assertEqual(len(d),24);self.assertEqual(set(d.sensitivity),{'MAIN','STEADY'});self.assertEqual(set(d.quantity),{'B1','S_STAT','T_WESAD'});self.assertEqual(meta['MAIN']['source_draw_sha256'],meta['STEADY']['source_draw_sha256']);self.assertTrue((d[d.endpoint=='E2'].zero_mass_draws==0).all());self.assertTrue(d.analysis_class.eq(b.LABEL).all());print('SYNTHETIC_B1_MAIN_STEADY_24_ROWS_PASS NO_B2')
    def test_mc_sign(self):
        d=pd.DataFrame([dict(seed=i,score='BELIEF_COMBINED',endpoint='E1',quantity='delta_cohort_bridge',unit='pp',value=1.) for i in b.SEEDS]);r=b.mc_summary(d);self.assertEqual(r.iloc[0]['sign_consistency'],'YES');d.loc[1,'value']=-1.;self.assertEqual(b.mc_summary(d).iloc[0]['sign_consistency'],'NO');d.loc[1,'value']=np.nan;self.assertTrue(np.isnan(b.mc_summary(d).iloc[0]['minimum']));print('SYNTHETIC_MC_SIGN_CONSISTENCY_PASS')
    def test_full_flags_table(self):
        rows=[];m=[];w=[]
        for k,e in itertools.product(c.TAUS,('E1','E2')):
            for q in b.CONTRASTS:
                for de,dg in itertools.product(b.DELTAS,repeat=2):
                    v=-12. if q=='delta_cohort_native' else 12.
                    rows.append(dict(score=k,endpoint=e,quantity=q,delta_e4_s=de,delta_gw5_s=dg,value=v,ci_low=v-1,ci_high=v+1))
            for q in ('delta_cohort_bridge','delta_total_bridge'):m.append(dict(score=k,endpoint=e,quantity=q,sign=1 if q=='delta_cohort_bridge' else 0))
            for sens in ('MAIN','STEADY'):w.append(dict(score=k,endpoint=e,quantity='B1',sensitivity=sens,value=12.,ci_low=11.,ci_high=13.))
        f=b.all_flags(pd.DataFrame(rows),pd.DataFrame(m),pd.DataFrame(w));self.assertEqual(len(f),32);self.assertTrue(f[f.contrast=='delta_cohort'].reason.eq('PREPROCESSING_DEPENDENT').all());self.assertTrue(f[f.contrast=='delta_total'].reason.eq('MC_UNSTABLE').all());self.assertTrue(f[f.contrast=='delta_device'].PRACTICAL.eq('YES').all());self.assertTrue(f[f.contrast=='B1'].EVIDENCE.eq('YES').all());self.assertTrue(f[f.stage=='FINAL'].FINAL_EVIDENCE.eq('NO').all());print('SYNTHETIC_FULL_FLAGS_32_ROWS_PASS')
    def test_bundle_allowlist(self):
        import zipfile
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);out=root/'outputs/X06_CB';out.mkdir(parents=True);report=root/b.REPORT;report.parent.mkdir();report.write_text('aggregate')
            for n in b.FILES+['SHA256SUMS.txt']:(out/n).write_text('aggregate')
            a=root/'outputs/X06_C';a.mkdir()
            for n in ('endpoints_zero.csv','config.json','regression_gate.json','SHA256SUMS.txt'):(a/n).write_text('aggregate')
            for n in b.CA_HASHES:
                p=root/'src/x06/ca_hf1'/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('# source')
            for n in c.SOURCE_HASHES:
                p=root/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('# source')
            st=root/'outputs/X06_STAGE/inference';st.mkdir(parents=True)
            for n in ('wesad_belief.csv','galaxy_belief.csv','dalia_belief_bridge_mc.csv'):(st/n).write_text('FORBIDDEN_WINDOW_TABLE')
            h=b.bundle(root,out,report);self.assertEqual(h,c.sha(root/b.BUNDLE))
            with zipfile.ZipFile(root/b.BUNDLE) as z:
                self.assertFalse(any('X06_STAGE' in n for n in z.namelist()));self.assertFalse(any(b'FORBIDDEN_WINDOW_TABLE' in z.read(n) for n in z.namelist() if not n.endswith('.py')))
            print('SYNTHETIC_BUNDLE_ALLOWLIST_PASS NO_WINDOW_TABLES')
    def test_one_time_guard(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);b.guard(p);(p/'outputs/X06_CB').mkdir(parents=True)
            with self.assertRaises(c.Stop):b.guard(p)
    def test_hf1_and_frozen_engine(self):
        ct.test_idmap_runtime(ct.test_only_idmap,reference_only=True);self.assertTrue(callable(self.engine[1].check_flags))
    def test_actual_archived_pairing_optional(self):
        if os.environ.get('CB_ARCHIVE_TEST')!='1':self.skipTest('archive-only test')
        p=self.root/'outputs/T04/windows_galaxy.csv';c.check(p,'a335c9bdb1d23b5480007f8a1dce4d513384fb1a47cd2299ba11acaa7adc8f4d');t=c.read_csv(p,c.TK+['session_index','t_start_utc_ms','ecg_shift_results_json']);a,bb,_,_,_=c.target_pair(t);sa,sb=b.shift_map(a),b.shift_map(bb);self.assertEqual(len(a),35659)
        for de,dg in itertools.product(b.DELTAS,repeat=2):
            valid=sa[de][0]&sb[dg][0];self.assertEqual(set(a.subject[valid]),set(c.TIDS))
        print('ARCHIVED_T04_81_POINT_PAIRING_PASS ALL_23_SUBJECT_DENOMINATORS_POSITIVE')
if __name__=='__main__':unittest.main(verbosity=2)
