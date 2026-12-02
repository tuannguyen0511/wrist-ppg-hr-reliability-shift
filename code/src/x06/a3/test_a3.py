"""Synthetic/mini-table checks with exact frozen T03 algorithms (fixture only)."""
import sys,tempfile,unittest
from pathlib import Path
import numpy as np,pandas as pd
import run_a3 as r

FIXTURE=Path(__file__).with_name('algorithms_fixture.py')
A=r.load_alg(FIXTURE if FIXTURE.is_file() else Path(__file__).resolve().parents[2]/'t03/algorithms.py')

def fixture():
    ids=['S1','S2','S3','S4']; rng=np.random.default_rng(20261126);rows=[];pred=[]
    for j,s in enumerate(ids):
        for i in range(302+j*4):
            err=2. if i%2==0 else 8.
            x=rng.normal(size=10);x[0]+=i%2*1.5
            rows.append(dict(subject=s,window_i=i,t_start_s=i*2,ecg_valid='NO' if i==0 else 'YES',HR_ECG=70.,**dict(zip(r.FEATURES,x))))
            pred.append(dict(subject=s,window_i=i,HR_BELIEF=70.+err,ENTROPY=.1+(i*4+j)/200.,STD=1.))
    t=pd.DataFrame(rows);t.loc[2,'R21']=np.nan;b=pd.DataFrame(pred)
    folds=[dict(held_out=s,train_subjects=[x for x in ids if x!=s]) for s in ids]
    return t,b,folds,ids

class Tests(unittest.TestCase):
    def test_fidelity_subject_weighted(self):
        d=pd.DataFrame(dict(subject=['S1','S2','S2','S2'],HR_BELIEF=[2.,8.,8.,8.],HR_ECG=[0.]*4))
        v=np.ones(4,bool);m=np.zeros(4,bool);a,_=r.fidelity(d,v,m,['S1','S2']);self.assertEqual(a,5.)
        self.assertTrue(r.fidelity_pass(7.14));self.assertFalse(r.fidelity_pass(np.nextafter(7.14,np.inf)))
        self.assertFalse(r.fidelity_pass(float('nan')))
    def test_mini_nested_loso(self):
        t,b,f,ids=fixture();d,v,m=r.merge_tables(t,b.sample(frac=1,random_state=3),ids);mae,e=r.fidelity(d,v,m,ids);self.assertTrue(r.fidelity_pass(mae))
        s,models,th=r.fit_locks(A,d,v,m,e,f,ids);self.assertEqual(len(s),len(t));self.assertTrue(s.loc[v,'score_BELIEF_COMBINED'].notna().all());self.assertTrue(s.loc[~v,'score_BELIEF_COMBINED'].isna().all());np.testing.assert_array_equal(s.score_BELIEF_ENTROPY,-d.ENTROPY)
        self.assertEqual(set(models['BELIEF_COMBINED']['outer_chosen_C']),set(ids));self.assertEqual(models['BELIEF_COMBINED']['features'],r.FEATURES)
        self.assertTrue(all(np.isfinite(x['tau']) for x in th.values()))
        # reconstruct serialized final model score without refitting
        mo=models['BELIEF_COMBINED'];x=d[r.FEATURES].to_numpy();x=np.where(np.isnan(x),mo['impute_medians'],x);z=(x-mo['scaler_mean'])/mo['scaler_scale'];score=1/(1+np.exp(z@np.asarray(mo['coefficients']).T+mo['intercept']));self.assertTrue(np.isfinite(score).all());u=v & ~m;ref=A.score_model(A.fit_model(d[r.FEATURES].to_numpy()[u],(e[u]>5).astype(int),mo['C']),d[r.FEATURES].to_numpy());np.testing.assert_allclose(score.ravel(),ref,rtol=1e-12,atol=1e-12)
    def test_frozen_csv_missing_marker(self):
        t,b,f,ids=fixture();t.loc[0,'HR_ECG']=np.nan
        for c in ['R21','A_SC','A_DIST']:t.loc[2,c]=np.nan
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'windows.csv';t.to_csv(p,index=False,na_rep='NOT_AVAILABLE')
            loaded=r.read_t03(p)
            d,v,m=r.merge_tables(loaded,b,ids)
            self.assertTrue(np.isnan(d.loc[0,'HR_ECG']))
            self.assertTrue(d.loc[2,['R21','A_SC','A_DIST']].isna().all())
            self.assertEqual(len(d),len(t));self.assertFalse(v[0]);self.assertTrue(v[2])
            mae,err=r.fidelity(d,v,m,ids);self.assertTrue(r.fidelity_pass(mae))
            scores,_,_=r.fit_locks(A,d,v,m,err,f,ids)
            self.assertTrue(scores.loc[v,'score_BELIEF_COMBINED'].notna().all())
            # Do not silently coerce unknown tokens.
            p.write_text(p.read_text().replace('NOT_AVAILABLE','UNRECOGNIZED_TOKEN',1))
            with self.assertRaises(ValueError):r.read_t03(p)
    def test_grid_reject(self):
        t,b,f,ids=fixture()
        with self.assertRaises(RuntimeError):r.merge_tables(t,b.iloc[:-1],ids)
        with self.assertRaises(RuntimeError):r.merge_tables(t,pd.concat([b,b.iloc[:1]]),ids)
    def test_missing_mask(self):
        t,b,f,ids=fixture();b.loc[3,'HR_BELIEF']=np.nan;d,v,m=r.merge_tables(t,b,ids);self.assertEqual(m.sum(),1);_,e=r.fidelity(d,v,m,ids);s,_,_=r.fit_locks(A,d,v,m,e,f,ids);self.assertTrue(s.loc[m,'score_BELIEF_COMBINED'].isna().all());self.assertTrue(s.loc[m,'score_BELIEF_ENTROPY'].isna().all())
    def test_bad_fold(self):
        t,b,f,ids=fixture();f[0]['train_subjects'][0]='S1'
        with self.assertRaises(RuntimeError):r.validate_folds(f,ids)
    def test_hash_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);(p/'a').write_text('a');r.write_sums(p/'sums',{'a':r.sha(p/'a')});self.assertEqual(len(r.verify_sums(p,p/'sums',1)),1);(p/'a').write_text('b')
            with self.assertRaises(RuntimeError):r.verify_sums(p,p/'sums',1)
            with self.assertRaises(RuntimeError):r.safe(p,'../a')
    def test_threshold_unreachable_stops(self):
        with self.assertRaisesRegex(RuntimeError,'TAU_TOLERANCE_UNREACHABLE'):
            r.threshold(A,np.ones(10),np.array(['S1']*10),np.ones(10,bool),np.zeros(10,bool))
    def test_report_gate_fail(self):
        hand=dict(TOTAL_HOURS=1,TOTAL_HOURS_NOTE='lower bound',DETERMINISM='ON',MATCHED_WINDOWS=10,UNMATCHED_WINDOWS=0);spec=dict(gpu_lock_sha256='test');text=r.report_text(hand,spec,8.,'IMPLEMENTATION_FIDELITY_FAIL');self.assertNotIn('TAU_BELIEF_',text);self.assertTrue(text.endswith('DIRECTOR HANDOFF (PROJECT=NCHU_5090_A01, TASK=X06-A)\n'))

if __name__=='__main__':unittest.main(verbosity=2)
