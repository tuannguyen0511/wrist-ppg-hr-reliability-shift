"""Synthetic checks. Actual HF6 idmap versus brute force is mandatory on PC."""
import os, sys, unittest, tempfile, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
import run_ca as c
from hf1_bootstrap import partitioned_idmap, zero_mass_mask

def brute(v,s,sel,ids,draws):
    # Independent literal subject-cluster replication, each sampled subject has unit mass.
    v=np.asarray(v,float);s=np.asarray(s);sel=np.asarray(sel,bool)&np.isfinite(v);out=[]
    for draw in draws:
        a=[];w=[]
        for j in draw:
            x=v[sel&(s==ids[j])]
            if len(x):a.extend(x);w.extend([1/len(x)]*len(x))
        if not a:out.append(np.nan);continue
        a=np.asarray(a);w=np.asarray(w);k=np.argsort(a,kind='stable');cum=np.cumsum(w[k]);out.append(a[k[min(np.searchsorted(cum,.9*cum[-1]-1e-12),len(k)-1)]])
    return np.asarray(out)

def test_only_idmap(v,s,sel,ids,draws):
    # Independent test double, not a replacement for the frozen HF6 function.
    v=np.asarray(v,float);s=np.asarray(s);sel=np.asarray(sel,bool)&np.isfinite(v);v=v[sel];s=s[sel]
    lookup={sid:i for i,sid in enumerate(ids)};j=np.array([lookup[x] for x in s]);order=np.argsort(v,kind='stable');v=v[order];j=j[order];den=np.bincount(j,minlength=len(ids));result=[]
    for draw in draws:
        count=np.bincount(draw,minlength=len(ids));w=np.divide(count,den,out=np.zeros(len(ids),float),where=den>0)[j];mass=w.sum()
        result.append(np.nan if mass==0 else v[np.searchsorted(np.cumsum(w),.9*mass-1e-12)])
    return np.asarray(result)

def idmap_fixture():
    # Deliberately nonlexicographic subject order, unequal selected counts, repeated IDs,
    # one subject without selected windows, missing error, all-empty draw.
    ids=['S1','S2','S10','S3'];s=np.array(['S10','S1','S2','S10','S1','S3','S2','S10','S2','S2','S2','S2','S2']);v=np.array([3.,1.,4.,9.,2.,15.,8.,11.,np.nan,5.,6.,7.,10.]);sel=np.array([1,1,1,1,1,0,1,1,1,1,1,1,1],bool)
    draws=np.array([[0,1,2,2],[2,0,2,1],[3,3,3,3],[0,0,1,3],[2,2,2,2],[1,1,1,1],[3,3,0,0]],dtype=int)
    return v,s,sel,ids,draws

def test_idmap_runtime(fn,reference_only=False):
    args=idmap_fixture();actual,zero=partitioned_idmap(fn,*args);expected=brute(*args)
    c.need(zero.tolist()==[False,False,True,False,False,False,False],'HF1_FIXTURE_MASS_MASK_FAIL')
    c.need(actual.shape==expected.shape and np.array_equal(np.isnan(actual),np.isnan(expected)) and np.allclose(actual,expected,rtol=0,atol=1e-12,equal_nan=True),'HF6_IDMAP_BRUTE_FORCE_FAIL')
    name='SYNTHETIC_WRAPPER_VS_BRUTE_FORCE_PASS' if reference_only else 'REAL_FROZEN_HF6_WRAPPER_VS_BRUTE_FORCE_PASS'
    print(c.LABEL+' '+name+' DRAWS='+str(len(expected))+' POSITIVE_MASS=6 ZERO_MASS=1 ORDER_RESTORED=YES',flush=True)

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root=Path(os.environ.get('CA_TEST_ROOT',Path.cwd()));cls.root=root;cls.engine=c.load_engine(root,with_patch=False)
    def test_frozen_functions(self):
        a,s,_=self.engine;self.assertTrue(callable(a.rank_keep) and callable(a.weighted_quantile) and callable(a.score_model) and callable(s.summary_point) and callable(s.check_flags))
        self.assertEqual(c.draws_for()[0].shape,(2000,15));self.assertEqual(c.draws_for()[1].shape,(2000,23));np.testing.assert_array_equal(c.draws_for()[0],c.draws_for()[0])
    def test_numeric_markers_and_join(self):
        d=pd.DataFrame({'x':['1.5','NOT_AVAILABLE; not measurable under frozen pipeline',np.nan]});np.testing.assert_allclose(c.num(d,'x'),[1.5,np.nan,np.nan],equal_nan=True)
        with self.assertRaises(ValueError):c.num(pd.DataFrame({'x':['invalid']}),'x')
        a=pd.DataFrame({'subject':['S1','S1'],'window_i':[0,1]});b=a.iloc[::-1].assign(hr=[2,1]);self.assertEqual(c.join(a,b,c.SK).hr.tolist(),[1,2]);
        with self.assertRaises(c.Stop):c.join(a,b.iloc[:1],c.SK)
    def test_model_restoration(self):
        m={'features':c.FEATURES,'classes':[0,1],'score':'P(y=0)','C':1,'impute_medians':list(range(10)),'scaler_mean':[1]*10,'scaler_scale':[2]*10,'coefficients':[[.2]*10],'intercept':[.3]};x=np.arange(30,dtype=float).reshape(3,10);x[0,1]=np.nan
        p=c.restore_model(m);a=self.engine[0].score_model(p,x);y=np.where(np.isnan(x),np.array(m['impute_medians']),x);expected=expit(-(((y-1)/2)@np.full(10,.2)+.3));np.testing.assert_allclose(a,expected,rtol=0,atol=1e-14)
    def test_idmap_fixture_and_reject_wrong_result(self):
        args=idmap_fixture();expected=brute(*args);self.assertTrue(np.isnan(expected[2]));self.assertEqual(expected[4],11.0)
        test_idmap_runtime(test_only_idmap,reference_only=True) # harness only, actual frozen implementation tested separately
        with self.assertRaises((c.Stop,ValueError)):test_idmap_runtime(lambda *a:np.zeros(len(a[-1])))
        print('SYNTHETIC_IDMAP_HARNESS_PASS (reference double only)')
    def test_partition_mixed_and_homogeneous(self):
        args=idmap_fixture();v,s,sel,ids,draws=args;before=draws.copy();zero=zero_mass_mask(*args);calls=[]
        def mixed_defect_double(*a):
            mask=zero_mass_mask(*a);calls.append(a[-1].copy())
            if mask.any() and (~mask).any():raise IndexError('synthetic mixed-mass defect')
            return test_only_idmap(*a)
        with self.assertRaises(IndexError):mixed_defect_double(*args)
        calls.clear();test_idmap_runtime(mixed_defect_double,reference_only=True)
        self.assertEqual(len(calls),2);np.testing.assert_array_equal(calls[0],draws[~zero]);np.testing.assert_array_equal(calls[1],draws[zero]);np.testing.assert_array_equal(draws,before)
        for group in (~zero,zero):
            calls.clear();a=(v,s,sel,ids,draws[group]);r,m=partitioned_idmap(mixed_defect_double,*a)
            self.assertEqual(len(calls),1);np.testing.assert_array_equal(calls[0],draws[group]);np.testing.assert_allclose(r,brute(*a),atol=1e-12,rtol=0,equal_nan=True)
        print('SYNTHETIC_MIXED_DEFECT_ISOLATED; ONE_CALL_PER_NONEMPTY_GROUP; ORIGINAL_ORDER_PASS')
    def test_zero_mass_counts_and_ci_unchanged(self):
        def v(mask):
            mask=np.asarray(mask,bool);b=np.where(mask,np.nan,2.)
            return dict(E1=.8,E2=2.,E1_boot=np.array([.8,.8,.8]),E2_boot=b,rank_coverage=.8,n_valid=10,n_selected=8,n_valid_subjects=2,n_selected_subjects=2,reason='NONE',zero_mass_mask=mask)
        r={'S_NATIVE':v([1,0,0]),'S_BRIDGE':v([0,0,0]),'T_E4':v([0,1,0]),'T_GW5':v([0,0,0])}
        d=pd.DataFrame(c.output_rows(r,'BELIEF_COMBINED'));e=d[d.endpoint=='E2'].set_index('quantity');self.assertEqual(e.loc['S_NATIVE','zero_mass_draws'],1);self.assertEqual(e.loc['delta_cohort_native','zero_mass_draws'],2);self.assertEqual(e.loc['S_BRIDGE','zero_mass_draws'],0);self.assertTrue(np.isnan(e.loc['S_NATIVE','ci_low']));self.assertEqual(e.loc['S_NATIVE','status'],c.NA);self.assertTrue(d[d.endpoint=='E1'].zero_mass_draws.isna().all())
        r['T_GW5']['zero_mass_mask']=None;r['T_GW5']['E2']=np.nan;r['T_GW5']['E2_boot']=np.full(3,np.nan);r['T_GW5']['reason']='RANK_COVERAGE_UNREACHABLE'
        e=pd.DataFrame(c.output_rows(r,'BELIEF_COMBINED'));e=e[e.endpoint=='E2'].set_index('quantity');self.assertTrue(np.isnan(e.loc['T_GW5','zero_mass_draws']));self.assertTrue(np.isnan(e.loc['delta_device','zero_mass_draws']));self.assertEqual(e.loc['T_GW5','reason'],'RANK_COVERAGE_UNREACHABLE')
        print('SYNTHETIC_ZERO_MASS_REPORTING_AND_UNCHANGED_CI_PASS')
    def test_point_and_unreachable(self):
        alg,stats,_=self.engine;stats.bootstrap_p90=lambda *a: (_ for _ in ()).throw(AssertionError('OLD_BOOTSTRAP_CALLED'))
        ids=['S1','S2','S10'];sub=np.repeat(ids,10);n=len(sub);d=pd.DataFrame({'subject':sub});err=np.arange(n,dtype=float)/3;score=np.linspace(0,1,n);idx=np.tile(np.arange(10),3);draws=np.array([[0,1,2],[2,2,0],[1,1,1]]);valid=np.ones(n,bool);missing=np.zeros(n,bool)
        r=c.point((alg,stats,brute),c.data(d,idx,valid,err,missing,score,ids,draws,.25));self.assertEqual(r['n_selected'],24);self.assertAlmostEqual(r['rank_coverage'],.8);self.assertTrue(np.isfinite(r['E2_boot']).all())
        missing[:10]=True;r=c.point((alg,stats,brute),c.data(d,idx,valid,err,missing,score,ids,draws,.25));self.assertEqual(r['reason'],'RANK_COVERAGE_UNREACHABLE');self.assertTrue(np.isnan(r['E2']));self.assertTrue(np.isfinite(r['E1']))
    def test_drawwise_contrast(self):
        def v(x):return dict(E1=x,E2=x*2,E1_boot=np.array([x-.1,x+.1]),E2_boot=np.array([x*2-.2,x*2+.2]),rank_coverage=.8,n_valid=10,n_selected=8,n_valid_subjects=2,n_selected_subjects=2,reason='NONE',zero_mass_mask=np.zeros(2,bool))
        r={'S_NATIVE':v(.4),'S_BRIDGE':v(.5),'T_E4':v(.6),'T_GW5':v(.8)};d=pd.DataFrame(c.output_rows(r,'BELIEF_COMBINED'));self.assertEqual(len(d),18);q=d[(d.endpoint=='E1')&(d.quantity=='delta_total_bridge')].iloc[0];self.assertAlmostEqual(q.value,30);self.assertAlmostEqual(q.ci_low,30);self.assertAlmostEqual(q.ci_high,30);self.assertTrue(np.isnan(q.rank_coverage))
    def test_synthetic_full_belief_path(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);st=root/'outputs/X06_STAGE';(st/'inference').mkdir(parents=True)
            m={'features':c.FEATURES,'classes':[0,1],'score':'P(y=0)','C':1,'impute_medians':[0]*10,'scaler_mean':[0]*10,'scaler_scale':[1]*10,'coefficients':[[-.1]*10],'intercept':[0.0],'tau':c.TAUS['BELIEF_COMBINED']}
            (st/'models_belief.json').write_text(json.dumps({'BELIEF_COMBINED':m,'BELIEF_ENTROPY':{'tau':c.TAUS['BELIEF_ENTROPY']}}));(st/'thresholds_belief.json').write_text(json.dumps({k:{'tau':v} for k,v in c.TAUS.items()}))
            s=pd.DataFrame([(sid,i) for sid in c.SIDS for i in range(10)],columns=c.SK);s['t_start_s']=s.window_i*2;s['ecg_valid']='YES';s['HR_ECG']=70.;native=s[c.SK].copy();native['HR_BELIEF']=70.+s.window_i;native['ENTROPY']=.5+s.window_i/10;native.to_csv(st/'dalia_belief_oof.csv',index=False);bridge=native.copy();bridge['HR_BELIEF']+=1;bridge.to_csv(st/'inference/dalia_belief_bridge.csv',index=False);sc=s[c.SK].copy();sc['score_BELIEF_COMBINED']=.8;sc['score_BELIEF_ENTROPY']=-native.ENTROPY;sc.to_csv(st/'belief_oof_scores.csv',index=False)
            t=pd.DataFrame([(sid,dev,'sess',i) for dev in ['e4','galaxy'] for sid in c.TIDS for i in range(10)],columns=c.TK);t['device_present']='YES';t['t_start_utc_ms']=t.window_i*2000;t['session_index']=0;t['ecg_shift_results_json']='{"0":[true,70.0]}';
            for f in c.FEATURES:t[f]=1.
            pred=t[c.TK].copy();pred['HR_BELIEF']=70.+t.window_i;pred['ENTROPY']=.5+t.window_i/10;pred.loc[(pred.device=='galaxy')&(pred.window_i<3),'HR_BELIEF']=np.nan;pred.to_csv(st/'inference/galaxy_belief.csv',index=False,na_rep=c.NA)
            a,b,p,ha,hb=c.target_pair(t);ds=np.array([np.arange(15),np.arange(15)[::-1]]);dt=np.array([np.arange(23),np.arange(23)[::-1]])
            table,mae=c.belief(root,(self.engine[0],self.engine[1],test_only_idmap),s,a,b,p,ha,hb,ds,dt);self.assertEqual(len(table),36);self.assertEqual(mae,{'S_NATIVE':4.5,'S_BRIDGE':5.5});q=table[(table.endpoint=='E2')&(table.quantity=='T_GW5')];self.assertTrue(q.status.eq(c.NA).all());self.assertTrue(table.analysis_class.eq(c.LABEL).all());print('SYNTHETIC_FULL_BELIEF_PATH_36_ROWS_PASS')
    def test_path_and_one_time_guard(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);(p/'outputs/X06_C').mkdir(parents=True);p2=p/c.PROJECT;p2.mkdir();(p2/'outputs/X06_C').mkdir(parents=True)
            with self.assertRaisesRegex(c.Stop,'ONE_TIME_OUTPUT_EXISTS'):c.preflight(p2)
            for x in ['../x','raw/a','HR.csv','IBI.csv']:
                with self.assertRaises(c.Stop):c.safe(p,x)
    def test_real_archived_regression_optional(self):
        # The sandbox has the frozen T03/T04 derived tables and HF6 grid, not source_arm_summary.
        if os.environ.get('CA_ARCHIVE_REGRESSION')!='1':self.skipTest('archive-only test, production uses source_arm_summary.csv')
        for name,h in [('outputs/T03/windows_dalia.csv','237cd450cdbb4f0363a0a111fd90609ea07681d71c34f0a3f3dcdf5ba64093cf'),('outputs/T04/windows_galaxy.csv','a335c9bdb1d23b5480007f8a1dce4d513384fb1a47cd2299ba11acaa7adc8f4d'),('outputs/T04_HF6/grid_81.csv','2b49a6e7f51cc464fef186cee2386e981b99acde81ef53ebed306975d263aa73')]:c.check(self.root/name,h)
        g=pd.read_csv(self.root/'outputs/T04_HF6/grid_81.csv');g=g[(g.scope=='ALL')&(g.arm=='WELCH')&(g.method=='COMBINED')&(g.delta_e4_s==0)&(g.delta_gw5_s==0)&(g.quantity=='S')];expected={r.endpoint:float(r.value) for r in g.itertuples()};ds,dt=c.draws_for();diff=c.reg_diffs(self.root,self.engine,*c.inputs(self.root),ds,dt,source_expected=expected);self.assertTrue(all(x<=c.TOL for x in diff.values()));print('ARCHIVED_WELCH_REGRESSION_DIFFS='+json.dumps(diff,sort_keys=True))
if __name__=='__main__':unittest.main(verbosity=2)
