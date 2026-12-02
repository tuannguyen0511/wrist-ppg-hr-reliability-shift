"""Pre-real-data tests for HF4 Director-defined ECG and ACC transition rules."""
import importlib.util
import math
import pathlib
import sys
import unittest
import numpy as np

SRC=pathlib.Path(__file__).resolve().parents[2]/'src'/'t02_hf4'/'hf4.py'
spec=importlib.util.spec_from_file_location('hf4under_test',SRC)
hf=importlib.util.module_from_spec(spec);spec.loader.exec_module(hf)

class ECG_A3(unittest.TestCase):
    def make(self,fs=130,duration_s=300):
        n=fs*duration_s
        rng=np.random.default_rng(5090)
        v=rng.normal(0,0.2,n)
        t=np.arange(n,dtype=float)*1000./fs
        return t,v

    def test_300s_130_defect_free(self):
        t,v=self.make()
        m=hf.ecg_session_metrics(t,v,130,0,300000)
        for key in ('ecg_present_fraction','ecg_no_gap_fraction','ecg_no_flatline_fraction','ecg_no_extrema_plateau_fraction','ecg_combined_technical_fraction'):
            self.assertAlmostEqual(m[key],1.,delta=1e-9,msg=key)
        self.assertEqual(m['flatline_runs'],0)
        self.assertEqual(m['extrema_plateau_runs'],0)

    def test_one_2p5s_flat(self):
        t,v=self.make();v[100*130:100*130+325]=0.32
        m=hf.ecg_session_metrics(t,v,130,0,300000)
        self.assertAlmostEqual(m['ecg_no_flatline_fraction'],297.5/300,delta=1e-9)
        self.assertEqual(m['flatline_runs'],1)
        self.assertEqual(m['extrema_plateau_runs'],0)
        self.assertAlmostEqual(m['flatline_overlap_s'],2.5,delta=1e-9)

    def test_one_1s_file_extrema_plateau(self):
        t,v=self.make();v[100*130:101*130]=10.
        m=hf.ecg_session_metrics(t,v,130,0,300000)
        self.assertAlmostEqual(m['ecg_no_extrema_plateau_fraction'],299/300,delta=1e-9)
        self.assertEqual(m['extrema_plateau_runs'],1)
        self.assertEqual(m['flatline_runs'],0)

    def test_dalia_700hz_defect_free(self):
        t,v=self.make(fs=700)
        m=hf.ecg_session_metrics(t,v,700,0,300000)
        for key in ('ecg_present_fraction','ecg_no_gap_fraction','ecg_no_flatline_fraction','ecg_no_extrema_plateau_fraction','ecg_combined_technical_fraction'):
            self.assertAlmostEqual(m[key],1.,delta=1e-9,msg=key)

    def test_10s_gap_and_no_double_subtraction(self):
        t,v=self.make();keep=(t<100000)|(t>=110000)
        t=t[keep];v=v[keep]
        m=hf.ecg_session_metrics(t,v,130,0,300000)
        self.assertAlmostEqual(m['ecg_no_gap_fraction'],290/300,delta=1e-9)
        self.assertAlmostEqual(m['ecg_combined_technical_fraction'],290/300,delta=1e-9)
        # Artificial defect entirely in missing time must not be subtracted.
        ranges=hf.support_from_finite(t,v,130)
        pre=(ranges,[(102000.,104500.)],[(103000.,104000.)])
        r=hf.ecg_session_metrics(t,v,130,0,300000,pre)
        self.assertAlmostEqual(r['ecg_combined_technical_fraction'],290/300,delta=1e-9)
        self.assertEqual(r['flatline_runs'],1)
        self.assertAlmostEqual(r['flatline_overlap_s'],0,delta=1e-9)

    def test_boundary_spanning_defect_counts_both(self):
        t,v=self.make();v[99*130:101*130+65]=0.345
        pre=(hf.support_from_finite(t,v,130),*hf.ecg_defect_runs(t,v,130))
        a=hf.ecg_session_metrics(t,v,130,0,100000,pre)
        b=hf.ecg_session_metrics(t,v,130,100000,200000,pre)
        self.assertEqual(a['flatline_runs'],1)
        self.assertEqual(b['flatline_runs'],1)
        self.assertAlmostEqual(a['flatline_overlap_s'],1.,delta=1e-9)
        self.assertAlmostEqual(b['flatline_overlap_s'],1.5,delta=1e-9)

    def test_union_does_not_double_subtract_extremum_flat(self):
        t,v=self.make();v[100*130:103*130]=10.
        m=hf.ecg_session_metrics(t,v,130,0,300000)
        self.assertEqual(m['flatline_runs'],1)
        self.assertEqual(m['extrema_plateau_runs'],1)
        self.assertAlmostEqual(m['ecg_combined_technical_fraction'],297/300,delta=1e-9)

class CLOCK_AND_UNITS(unittest.TestCase):
    def test_locked_clock_rule(self):
        p=1710830000000
        self.assertEqual(p-hf.SHIFT_MS,1710797600000)
        self.assertEqual(hf.SHIFT_MS,32400000)

    def test_acc_magnitude_units(self):
        raw=np.array([64.,0.,0.])
        self.assertAlmostEqual(np.linalg.norm(raw/64.),1.)
        self.assertAlmostEqual(np.linalg.norm(np.array([9.80665,0.,0.])/9.80665),1.)
        self.assertAlmostEqual(np.linalg.norm(np.array([1000.,0.,0.])/1000.),1.)

class TRANSITION_B6(unittest.TestCase):
    def signal_run(self,shift_sec):
        # Synthetic onset at UTC 60 s, with a persistent 0.18 g RMS increase.
        tt=np.arange(0,120,0.04)
        rng=np.random.default_rng(5090)
        rms=np.where(tt<60+shift_sec,0.006+rng.normal(0,0.001,len(tt)),
                     0.19+rng.normal(0,0.002,len(tt)))
        return [(tt*1000.,rms)]

    def test_known_positive_2s_lag(self):
        a=hf.detect_onset(self.signal_run(0.),60000,'ENTER')
        b=hf.detect_onset(self.signal_run(+2.),60000,'ENTER')
        self.assertEqual(a['valid'],'YES');self.assertEqual(b['valid'],'YES')
        lag=(b['onset_utc_ms']-a['onset_utc_ms'])/1000.
        self.assertAlmostEqual(lag,+2.,delta=0.10)

    def test_known_negative_0p60s_lag(self):
        a=hf.detect_onset(self.signal_run(0.),60000,'ENTER')
        b=hf.detect_onset(self.signal_run(-0.6),60000,'ENTER')
        self.assertEqual(a['valid'],'YES');self.assertEqual(b['valid'],'YES')
        lag=(b['onset_utc_ms']-a['onset_utc_ms'])/1000.
        self.assertAlmostEqual(lag,-0.60,delta=0.10)

    def test_flat_step_not_valid(self):
        t=np.arange(0,120,0.04)*1000
        run=[(t,np.full(len(t),0.05))]
        result=hf.detect_onset(run,60000,'ENTER')
        self.assertEqual(result['valid'],'NO')

    def test_exit_reverse_threshold(self):
        t=np.arange(0,120,0.04)
        y=np.where(t<60,0.20,0.005)
        x=hf.detect_onset([(t*1000.,y)],60000,'EXIT')
        self.assertEqual(x['valid'],'YES')
        self.assertAlmostEqual((x['onset_utc_ms']-60000)/1000,0,delta=0.10)

    def test_pair_statistics(self):
        rows=[]
        for act in hf.ACTIVITIES:
            for bd in hf.BOUNDS:
                rows.append(dict(activity_label=act,boundary=bd,device='e4',valid='YES',onset_utc_ms=100000.,failure_reason='NONE'))
                rows.append(dict(activity_label=act,boundary=bd,device='galaxy',valid='YES',onset_utc_ms=100000.+600,failure_reason='NONE'))
                rows.append(dict(activity_label=act,boundary=bd,device='polar',valid='NO',failure_reason='NO_SOURCE'))
        l=hf.make_lag_rows('P02',rows)
        em=next(x for x in l if x['pair']=='e4-galaxy')
        self.assertEqual(em['n_valid'],6)
        self.assertEqual(em['transition_status'],'TRANSITION_PASS')
        self.assertEqual(em['offset_estimable'],'YES')
        self.assertAlmostEqual(em['median_lag_s'],.6,delta=1e-9)
        self.assertEqual(next(x for x in l if x['pair']=='e4-polar')['transition_status'],'TRANSITION_FLAG')

if __name__=='__main__':unittest.main()
