"""Small 3-subject synthetic integration of nested LOSO and train-only transforms.
No original DaLiA or GalaxyPPG data are read.
"""
import unittest,sys,pathlib,tempfile, numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'/'t03b'))
import modeling

class Integration(unittest.TestCase):
    def test_nested_loso_each_outer_subject_never_in_train(self):
        ids=['S1','S2','S3'];r=np.random.default_rng(20261121)
        sub=np.repeat(ids,64);x=r.normal(size=(192,13))
        x[:,0]=np.abs(x[:,0])+.2
        x[:,3]=4.0 # constant-feature path
        x[::11,2]=np.nan # inner-train imputation path
        y=np.tile(np.r_[np.zeros(32,int),np.ones(32,int)],3)
        old=modeling.SUBS
        try:
            modeling.SUBS=ids
            score,folds,final=modeling.nested_oof(x,y,sub,np.ones(192,bool),True,repeat_prefix='TEST')
        finally:
            modeling.SUBS=old
        self.assertEqual(len(folds),3)
        self.assertTrue(np.all(np.isfinite(score)))
        for f in folds:
            self.assertNotIn(f['held_out'],f['train_subjects'])
            self.assertEqual(f['n_test'],64)
            self.assertEqual(f['n_train'],128)
        self.assertEqual(len(final['features']),13)

if __name__=='__main__':unittest.main()
