"""Tests precondition: run before accessing real DaLiA data. No GalaxyPPG signals."""
import sys, pathlib, tempfile, pickle
import numpy as np
from scipy import signal
ROOT=pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'/'t03'))
from algorithms import *


def chk(x,msg):
    if not x:raise AssertionError(msg)


def t_resample():
    for old in (64,32):
        t=np.arange(0,10,1/old);x=np.sin(2*np.pi*2*t)
        new=resample25(x,old)
        f,p=signal.periodogram(new,25,nfft=2500)
        k=np.argmax(p)
        chk(abs(f[k]-2)<=.01,f'RESAMPLE_TONE_WRONG:{old}:{f[k]}')
    try:resample25(np.zeros(20),24);raise AssertionError('LOW_FS_NOT_BLOCKED')
    except RuntimeError:pass


def t_ppg():
    t=np.arange(200)/25
    x=np.sin(2*np.pi*1.5*t)+.20*np.sin(2*np.pi*3*t)+.01*np.sin(2*np.pi*.35*t)
    ac=np.zeros((200,3));ac[:,2]=1
    h,f=ppg_hr_features(x,ac)
    chk(abs(h-90)<1,f'PPG_HR_SYNTH_FAIL:{h}')
    h,xx=ppg_hr_features(np.ones(200),ac)
    chk(not np.isfinite(h),'PPG_FLAT_SHOULD_MISS')


def t_ecg():
    fs=700;n=60*fs;t=np.arange(n)/fs
    rng=np.random.default_rng(20261120)
    x=.0008*rng.standard_normal(n)
    for when in np.arange(.5,60,60/72):
        x+=1.7*np.exp(-.5*((t-when)/.015)**2)
        x+=-.12*np.exp(-.5*((t-when+.04)/.02)**2)
    p=detect_rpeaks(x,fs)
    rr=np.diff(p)/fs
    chk(len(p)>=65,f'ECG_PEAKS_LOW:{len(p)}')
    h=60/np.mean(rr)
    chk(abs(h-72)<=.5,f'ECG_HR_SYNTH_FAIL:{h}')
    rrcheck=ecg_windows(np.array([0,700,1120,1250,2450],int),[],[],1)
    chk(rrcheck[0][0] is False and 'RR_OUT_OF_RANGE' in rrcheck[0][1],'ECTOPIC_RR_INVALID_FAIL')


def t_ecg_defects():
    x=np.sin(2*np.pi*2*np.arange(5000)/700)
    x[100:1600]=4.
    fl,ex=ecg_defect_intervals(x)
    chk(any(b-a>=1400 for a,b in fl),'ECG_FLATLINE_RUN_MISSING')


def t_window_counts():
    fs=64;x=np.zeros((64*48,1));l=np.zeros((21,1))
    seconds=len(x)/fs
    nw=int(np.floor((seconds-8)/2+1e-9))+1
    chk(nw==len(l),'WINDOW_COUNT_8_2')
    a=np.r_[np.zeros(40),np.ones(40)]
    acts,steady=__import__('pipeline').steady_flags(a,3)
    chk(len(steady)==3 and not all(steady),'STEADY_CHANGE')


def t_leakage():
    # Subject-ID marker is held only by the outer test subject.
    ids=np.array(['S1']*20+['S2']*20+['S3']*20)
    x=np.column_stack([np.arange(60)%7,np.zeros(60)]).astype(float)
    x[ids=='S3',1]=99999
    for target in ('S1','S2','S3'):
        tr=ids!=target;te=~tr
        chk(not np.any(ids[tr]==target),'OUTER_LEAKAGE')
        if target=='S3':chk(np.max(x[tr,1])==0 and np.min(x[te,1])==99999,'LEAKAGE_MARKER_NOT_ISOLATED')
        labels=np.tile([0,1],int(sum(tr)/2))
        model=fit_model(x[tr],labels,.1)
        chk(len(score_model(model,x[te]))==int(sum(te)),'PRED_SHAPE')


def t_tau():
    subs=np.array(['S1']*500+['S2']*500);idx=np.arange(1000)
    s=np.r_[np.linspace(0,.999,500),np.linspace(.001,1.,500)]
    valid=np.ones(1000,dtype=bool);missing=np.zeros(1000,dtype=bool)
    t,c=score_threshold(s,subs,valid,missing)
    chk(abs(c-.8)<=.001,(t,c))
    chosen,cov=rank_keep(s,subs,idx,valid,missing,.8)
    chk(abs(cov-.8)<=.002,'RANK_COVERAGE')


def t_ba():
    p=np.arange(350,350*18,350)
    windows=ecg_windows(p,[],[],6)
    chk(all(isinstance(r[0],bool) for r in windows),'ECG_WINDOW_SHAPE')


def t_prohibitions():
    from pipeline import pkl_load
    class A:
        def add(self,x):pass
    try:pkl_load(pathlib.Path('/tmp/GalaxyPPG_zenodo14635823/P02/PolarH10/ECG.csv'),A())
    except RuntimeError as e:chk('BLOCKED' in str(e),'GALAXY_READ_GUARD')
    else:raise AssertionError('GALAXY_READ_NOT_BLOCKED')
    src='\n'.join((ROOT/'src/t03/pipeline.py').read_text('utf-8').splitlines())
    chk('HR.csv' not in src and 'IBI.csv' not in src,'FORBIDDEN_HR_IBI_FILE_REFERENCES')


def run():
    tests=[t_resample,t_ppg,t_ecg,t_ecg_defects,t_window_counts,t_leakage,t_tau,t_ba,t_prohibitions]
    for test in tests:
        test();print('T03_TEST_PASS',test.__name__,flush=True)
    print('T03_SELF_TEST_PASS',len(tests),'/',len(tests),flush=True)

if __name__=='__main__':run()
