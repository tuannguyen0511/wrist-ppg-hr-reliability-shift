"""NCHU_5090_A01-T03 algorithms. Independent implementation; no GalaxyPPG access.
All fixed parameters follow ORDER_NCHU_5090_A01-T03, issued 2026-11-20.
"""
from __future__ import annotations
import math
import numpy as np
import pandas as pd
from scipy import signal, stats
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

FS_ECG, FS_BVP, FS_ACC, FS_COMMON = 700, 64, 32, 25
FEATURES = ['SC','R21','SE','SK','KU','AC','A_RMS','A_SDMAX','A_SC','A_DIST']
C_GRID=(0.01,0.1,1.0,10.0)
SEED=20261120


def resample25(x, orig):
    if orig < 25:raise RuntimeError('INPUT_FS_BELOW_25_HZ')
    x=np.asarray(x,dtype=float)
    g=math.gcd(int(orig),25)
    return signal.resample_poly(x,25//g,int(orig)//g,axis=0) # SciPy default Kaiser


def runs(condition, min_duration_samples):
    a=np.asarray(condition,dtype=bool)
    if not a.size:return []
    changes=np.diff(np.r_[False,a,False].astype(np.int8))
    return [(int(i),int(j)) for i,j in zip(np.where(changes==1)[0],np.where(changes==-1)[0]) if j-i>=min_duration_samples]


def ecg_defect_intervals(raw,fs=700):
    """Reconstruct HF4 nominal-clock flatline and source-extrema plateau runs.
    Returned half-open intervals are in samples. DaLiA cannot show missing timestamp gaps.
    """
    x=np.asarray(raw,dtype=float).ravel()
    finite=np.isfinite(x)
    flat=np.r_[False,(x[1:]==x[:-1]) & finite[1:] & finite[:-1]]
    # For a flat run of k identical values, k-1 consecutive differences are true.
    f=[(max(0,a-1),b) for a,b in runs(flat,int(math.ceil(2*fs))-1) if (b-a+1)>=int(math.ceil(2*fs))]
    xx=x[finite]
    if xx.size==0:return f,[]
    lo,hi=np.min(xx),np.max(xx)
    e=runs(finite & ((x==lo)|(x==hi)),int(math.ceil(.5*fs)))
    return f,e


def overlap_interval(start,end,intervals):
    return any(a<end and b>start for a,b in intervals)


def detect_rpeaks(ecg, fs=700):
    """Fixed 5-20Hz BP, first-difference envelope, trailing 10s rolling P95.
    scipy.find_peaks height vector is exact sample-level threshold; labels are unused.
    """
    x=np.asarray(ecg,dtype=float).ravel()
    if len(x)<fs*8:raise RuntimeError('ECG_TOO_SHORT')
    if not np.all(np.isfinite(x)):
        # Strict integrity rather than modifying physiology or interpolating ECG.
        raise RuntimeError('ECG_NONFINITE: ECG detector cannot apply fixed zero-phase filter')
    sos=signal.butter(3,[5,20],fs=fs,btype='bandpass',output='sos')
    y=signal.sosfiltfilt(sos,x)
    dx=np.diff(y,prepend=y[0]);env=dx*dx
    env=np.convolve(env,np.ones(int(round(.15*fs)))/int(round(.15*fs)),mode='same')
    # Numeric exact rolling quantile (trailing 10 seconds), O(n log(window)), pandas 2.2.3.
    threshold=.30*pd.Series(env).rolling(window=int(10*fs),min_periods=1).quantile(.95).to_numpy()
    cand,_=signal.find_peaks(env,distance=int(math.ceil(.30*fs)),height=threshold)
    hw=int(round(.05*fs))
    pts=[]
    for p in cand:
        a=max(0,int(p)-hw);b=min(len(y),int(p)+hw+1)
        pts.append(a+int(np.argmax(np.abs(y[a:b]))))
    # Refinement may cause duplicates / <0.3 s. Keep maximum |y| in conflicting candidates.
    if not pts:return np.array([],dtype=int)
    pts=np.array(sorted(set(pts)),dtype=int)
    if pts.size>1:
        selected=[int(pts[0])]
        for p in pts[1:]:
            if p-selected[-1] < math.ceil(.30*fs):
                if abs(y[p])>abs(y[selected[-1]]):selected[-1]=int(p)
            else:selected.append(int(p))
        pts=np.asarray(selected,dtype=int)
    return pts


def ecg_windows(peaks,defects_flat,defects_extrema,n_windows,fs=700):
    out=[]
    for i in range(n_windows):
        a=int(round(2*i*fs));b=int(round((2*i+8)*fs));ps=peaks[(peaks>=a)&(peaks<b)]
        why=[]
        if len(ps)<4:why.append('R_PEAK_LT4')
        rr=np.diff(ps)/fs
        if rr.size:
            if np.any((rr<.30)|(rr>2.)):why.append('RR_OUT_OF_RANGE')
            med=np.median(rr)
            if not np.isfinite(med) or np.mean(np.abs(rr-med)<=.3*med)<.8:why.append('RR_MEDIAN_INCONSISTENT')
        if overlap_interval(a,b,defects_flat):why.append('HF4_FLATLINE_OVERLAP')
        if overlap_interval(a,b,defects_extrema):why.append('HF4_EXTREMA_PLATEAU_OVERLAP')
        valid=not why
        h=float(60/np.mean(rr)) if valid and rr.size else None
        out.append((valid,'OK' if valid else '|'.join(why),h,int(len(ps))))
    return out


def ppg_hr_features(ppg, acc):
    """One 8s window, at 25 Hz. Peaks from 4s Welch (100 samples, 75% overlap)."""
    pp=np.asarray(ppg,dtype=float).ravel();ac=np.asarray(acc,dtype=float).reshape(-1,3)
    vals={k:float('nan') for k in FEATURES}
    if len(pp)!=200 or ac.shape!=(200,3):return float('nan'),vals
    if not np.all(np.isfinite(pp)) or not np.all(np.isfinite(ac)):return float('nan'),vals
    f,p=signal.welch(pp,fs=25,window='hann',nperseg=100,noverlap=75,nfft=4096,detrend='linear')
    band=(f>=.7)&(f<=3.5)
    inds=np.flatnonzero(band)
    if np.ptp(pp)<1e-12 or not inds.size:return float('nan'),vals
    peaks,_=signal.find_peaks(p)
    peaks=peaks[band[peaks]]
    if len(peaks)==0:return float('nan'),vals
    ordered=sorted(peaks,key=lambda z:(-p[z],z));q=ordered[0]
    # Quadratic interpolation of PSD in linear power (recorded convention).
    sub=0.
    if 0<q<len(p)-1:
        den=(p[q-1]-2*p[q]+p[q+1]);
        if abs(den)>1e-30:sub=float(np.clip(.5*(p[q-1]-p[q+1])/den,-1,1))
    fppg=float(f[q]+sub*(f[1]-f[0]));hr=60*fppg
    full=(f>=.5)&(f<=4.)
    tot=np.sum(p[full]); psum=np.sum(p[full & (np.abs(f-fppg)<=.15)])
    vals['SC']=float(psum/tot) if tot>0 else float('nan')
    vals['R21']=float(p[ordered[1]]/p[q]) if len(ordered)>1 and p[q]>0 else float('nan')
    pr=p[full]/tot if tot>0 else np.array([])
    vals['SE']=float(-np.sum(pr[pr>0]*np.log(pr[pr>0]))/np.log(len(pr))) if len(pr)>1 else float('nan')
    vals['SK']=float(stats.skew(pp,bias=False)) if np.std(pp)>0 else float('nan')
    vals['KU']=float(stats.kurtosis(pp,bias=False)) if np.std(pp)>0 else float('nan')
    pp0=pp-np.mean(pp)
    # Normalised autocorrelation of full 8s window; 0.286-1.5s lags.
    co=signal.correlate(pp0,pp0,mode='full',method='fft')[len(pp)-1:]
    a=int(math.ceil(25*60/210));b=int(math.floor(25*60/40))
    vals['AC']=float(np.max(co[a:b+1]/co[0])) if co[0]>0 else float('nan')
    # Detrend magnitude; per-axis SD of *raw* g axes is DC-invariant.
    mag=np.linalg.norm(ac,axis=1)
    dm=signal.detrend(mag,type='linear')
    vals['A_RMS']=float(np.sqrt(np.mean(dm**2)))
    vals['A_SDMAX']=float(np.max(np.std(ac,axis=0)))
    fa,pa=signal.welch(dm,fs=25,window='hann',nperseg=100,noverlap=75,nfft=4096,detrend='linear')
    good=(fa>=.5)&(fa<=4.)
    acpeaks,_=signal.find_peaks(pa)
    acpeaks=acpeaks[good[acpeaks]]
    if len(acpeaks)>0 and np.sum(pa[good])>0:
        k=max(acpeaks,key=lambda z:pa[z]); f_acc=float(fa[k])
        vals['A_SC']=float(np.sum(pa[good & (np.abs(fa-f_acc)<=.15)])/np.sum(pa[good]))
        vals['A_DIST']=float(min(abs(fppg-f_acc),abs(fppg-2*f_acc)))
    return hr,vals


def fit_model(x,y,c):
    imp=SimpleImputer(strategy='median',keep_empty_features=True)
    xx=imp.fit_transform(x)
    scale=StandardScaler();xx=scale.fit_transform(xx)
    if len(np.unique(y))!=2:raise RuntimeError('ML_CLASS_DIVERSITY_NOT_MET')
    model=LogisticRegression(C=float(c),penalty='l2',solver='liblinear',max_iter=1000,random_state=SEED)
    model.fit(xx,y)
    if model.n_iter_[0]>=1000:raise RuntimeError('ML_NON_CONVERGENCE')
    return (imp,scale,model)


def score_model(params,x):
    imp,scale,model=params
    z=scale.transform(imp.transform(x))
    i0=list(model.classes_).index(0)
    return model.predict_proba(z)[:,i0]


def score_threshold(scores,subjects,valid,missing,coverage=.8,tol=.001):
    s=np.asarray(scores,dtype=float);sub=np.asarray(subjects);ok=np.asarray(valid,dtype=bool);ms=np.asarray(missing,dtype=bool)
    good=np.isfinite(s)&ok&(~ms)
    uniq=sorted(set(sub[ok]));assert len(uniq)>0
    def cov(t):return float(np.mean([np.sum(good&(sub==a)&(s>=t))/np.sum(ok&(sub==a)) for a in uniq]))
    if cov(-np.inf)<coverage-tol:raise RuntimeError('TARGET_COVERAGE_UNREACHABLE_MISSING_HR')
    v=np.unique(s[good]);lo=float(np.nextafter(v[0],-np.inf));hi=float(np.nextafter(v[-1],np.inf))
    best=(float('inf'),float('nan'),float('nan'))
    for _ in range(70):
        mid=lo+(hi-lo)/2
        c=cov(mid);err=abs(c-coverage)
        if err<best[0]:best=err,mid,c
        if err<=tol:return mid,c
        if c>coverage:lo=mid
        else:hi=mid
    if best[0]>tol:raise RuntimeError(f'TAU_TOLERANCE_UNREACHABLE; nearest={best[2]:.6f}')
    return best[1],best[2]


def rank_keep(scores,subs,indices,valid,missing,fraction):
    s=np.asarray(scores,dtype=float);subs=np.asarray(subs);idx=np.asarray(indices)
    valid=np.asarray(valid,dtype=bool);missing=np.asarray(missing,dtype=bool)
    eligible=valid&np.isfinite(s)&(~missing)
    users=sorted(set(subs[valid]))
    # Subject-weighted global rank: eligible window contributes 1 / n_ECGvalid(subject).
    weights=np.zeros(len(s));
    for sub in users:weights[eligible&(subs==sub)]=1/np.sum(valid&(subs==sub))/len(users)
    rank=np.lexsort((subs,idx,-np.nan_to_num(s,nan=-np.inf)))
    rank=rank[eligible[rank]]
    if weights[rank].sum()+1e-12 < fraction:raise RuntimeError('RANK_COVERAGE_UNREACHABLE')
    cumul=np.cumsum(weights[rank])
    k=int(np.argmin(np.abs(cumul-fraction)))
    chosen=np.zeros(len(s),dtype=bool);chosen[rank[:k+1]]=True
    return chosen,float(np.sum(weights[chosen]))


def weighted_quantile(values,subjects,q):
    v=np.asarray(values,dtype=float);sub=np.asarray(subjects)
    ok=np.isfinite(v);v=v[ok];sub=sub[ok]
    uniq=sorted(set(sub));
    if not uniq:return float('nan')
    w=np.zeros(len(v))
    for a in uniq:w[sub==a]=1/(len(uniq)*np.sum(sub==a))
    ix=np.argsort(v,kind='stable');cum=np.cumsum(w[ix]);return float(v[ix[min(np.searchsorted(cum,q,side='left'),len(ix)-1)]])


def weighted_mae(values,subjects):
    v=np.asarray(values,dtype=float);s=np.asarray(subjects);return float(np.mean([np.mean(v[(s==x)&np.isfinite(v)]) for x in set(s) if np.any((s==x)&np.isfinite(v))]))


def inner_loso_c(x,y,sub,grid=C_GRID):
    ids=np.unique(sub);acc=[]
    for c in grid:
        ll=[]
        for sid in ids:
            tr=sub!=sid;te=~tr
            model=fit_model(x[tr],y[tr],c)
            s=np.clip(score_model(model,x[te]),1e-8,1-1e-8)
            loss=-(1-y[te])*np.log(s)-y[te]*np.log(1-s)
            ll.append(float(np.mean(loss)))
        acc.append(float(np.mean(ll)))
    return float(grid[np.argmin(acc)]),{str(k):v for k,v in zip(grid,acc)}
