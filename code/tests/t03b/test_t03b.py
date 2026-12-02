"""T03B synthetic acceptance: source-shaped signals only, never real study input."""
import unittest, sys, pathlib, os
import numpy as np
from scipy import signal
ROOT=pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'/'t03b'))
from features import feature_window,pulses_from_window,bp25,spectral_values,fft_grid
from modeling import TrainOnlyTransform
from common import MOS_NAMES,guard_install

class TestMOS(unittest.TestCase):
    def test_names_and_director_count_discrepancy(self):
        self.assertEqual(len(MOS_NAMES),13) # Director document says 14, explicitly lists 13.
    def test_pulse_train(self):
        t=np.arange(200)/25.
        x=np.sin(2*np.pi*1.2*t)
        p=pulses_from_window(x)
        self.assertGreater(len(p),2)
        z=feature_window(x,np.cos(2*np.pi*.4*t)*.1)
        self.assertLess(abs(z['Width']-1/1.2),.02)
        self.assertEqual(z['Npeaks'],1.)
        self.assertGreater(z['SigSim'],.99)
    def test_spectral_relpower(self):
        t=np.arange(200)/25.
        x=np.sin(2*np.pi*1.5*t)
        self.assertGreater(spectral_values(x)['RelPower'],.9)
        rng=np.random.default_rng(20261121)
        v=spectral_values(rng.normal(size=len(x)))['RelPower']
        self.assertLess(v,.4)
    def test_missing_when_fewer_two_pulses(self):
        z=feature_window(np.zeros(200),np.ones(200))
        self.assertTrue(np.isnan(z['SigSim']))
        self.assertTrue(np.isnan(z['RelPower']))
        self.assertTrue(np.isfinite(z['MeanACC']))
    def test_fft_grid(self):
        x=np.random.default_rng(30).normal(size=(4,200))
        a=fft_grid(x)
        self.assertEqual(a.shape,(4,1025))
        self.assertAlmostEqual(np.fft.rfftfreq(6400,d=1/25)[1024],4.0,places=12)
        self.assertTrue(np.all(np.isfinite(a)))
        self.assertLess(np.max(np.abs(np.mean(a,axis=1))),1e-5)
    def test_boxcox_train_only_leakage(self):
        x=np.array([[1,4],[2,8],[3,6],[5,10]],float)
        a=TrainOnlyTransform(True).fit(x)
        vals=a.transform(np.array([[2.,5.],[500_000.,5.]]))
        b=TrainOnlyTransform(True).fit(x)
        _=b.transform(np.array([[-1_000_000.,1.]]))
        self.assertTrue(np.array_equal(a.shift,b.shift))
        self.assertTrue(np.allclose(vals[0],a.transform([[2,5]])[0]))
    def test_file_guard(self):
        guard_install()
        with self.assertRaisesRegex(RuntimeError,'FORBIDDEN_GALAXYPPG_FILE_OPEN'):
            open('/tmp/GalaxyPPG_zenodo14635823/P01/ECG.csv','r')
        with self.assertRaisesRegex(RuntimeError,'FORBIDDEN_HR_IBI_FILE_OPEN'):
            open('/tmp/PPG-DaLiA/HR.csv','r')

class TestCNN(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch=torch
        torch.set_num_threads(2)
    def test_forward_deterministic_and_count(self):
        from cnn import DeepPPG,seed_all
        torch=self.torch
        seed_all(20261121);m=DeepPPG().eval()
        x=torch.randn((2,7,4,1025))
        with torch.no_grad():a=m(x).clone();b=m(x)
        self.assertEqual(a.shape,(2,))
        self.assertTrue(torch.equal(a,b))
        p=sum(z.numel() for z in m.parameters())
        print('T03B_CNN_PARAMETER_COUNT',p,flush=True)
        self.assertGreater(p,1_000_000)
    def test_overfit_one_batch(self):
        """Full CNN overfits four known synthetic HRs; only test bias is warm-started."""
        from cnn import DeepPPG,seed_all
        torch=self.torch
        seed_all(20261121);m=DeepPPG().train();opt=torch.optim.Adam(m.parameters(),lr=.001)
        x=torch.randn((4,7,4,1025));y=torch.tensor([70.,72.,74.,76.])
        # Synthetic unit test only: initialize final offset to the known batch mean.
        # Production models use the standard random initialization.
        with torch.no_grad():m.fc2.bias.fill_(72.)
        reached=False;best=np.inf
        for j in range(160):
            m.train()
            z=m(x);loss=torch.mean(torch.abs(z-y));opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            m.eval()
            with torch.no_grad():test=float(torch.mean(torch.abs(m(x)-y)))
            best=min(best,test)
            if test<1.:reached=True;break
        print('T03B_CNN_SYNTHETIC_OVERFIT',f'step={j+1}',f'mae_bpm={best:.6f}',flush=True)
        self.assertTrue(reached)

if __name__=='__main__':unittest.main(verbosity=2)
