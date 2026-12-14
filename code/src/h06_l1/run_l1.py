"""Independent L1 implementation from ADDENDUM_L and the two specifications only."""
import argparse
import hashlib
import io
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

# Install the read guard before importing numerical packages.
def audit(event, args):
    if event == 'open' and args:
        p = args[0]
        if isinstance(p, (str, bytes, os.PathLike)):
            s = os.fsdecode(p).casefold()
            if 'hr.csv' in s or 'ibi.csv' in s:
                raise PermissionError('L1_FORBIDDEN_HR_OR_IBI_PATH')

sys.addaudithook(audit)
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import scipy
from scipy import signal, stats
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

LOCK = '7122ad6fa3ff092be57810bd59e92a0e5314abbe0ca29c611a89e522127ee902'
LOCK_PATH = Path('plan/16_Addendum_L_reimplementation_forecast.md')
FS = 25
N = 200
STRIDE = 50
CS = (0.01, 0.1, 1., 10.)
SEED = 20261120
FEATURES = ('SC', 'R21', 'SE', 'SK', 'KU', 'AC', 'A_RMS', 'A_SDMAX', 'A_SC', 'A_DIST')
TARGET = 0.8
EPS = 1e-7
POLAR_CLOCK_SHIFT_S = -32400.0
DECISIONS = '''# L1 implementation decisions

This is an independent, exploratory post-results implementation from the supplied specifications. No project code, fitted models or project results are used. No agreement verdict is calculated here; the Director compares the aggregate output with the locked project results using Addendum L. Only offset zero and Welch COMBINED are implemented.

## Input and time
- DaLiA: the source schedule starts at ECG time zero, with complete eight-second windows on a two-second grid through the ECG duration. The supplied HR labels and activity labels are not used for reference, selection or model fitting. The pickle is assumed to be the trusted public dataset; pickle deserialization is not safe for arbitrary files.
- GalaxyPPG: exclude P01. Use E4 timestamp / 1e6, GalaxyWatch timestamp / 1e3 and Polar phoneTimestamp / 1e3. Subtract a common participant event-clock origin in native timestamp units before resampling. HF3: subtract exactly 32400 seconds from Polar phoneTimestamp after conversion to relative seconds, and leave all other clocks unchanged. Owner timestamp-only diagnostics found no temporal support before this correction and full recording-envelope support for 35716 scheduled windows in all 23 participants after it; all four wrist streams supported the original event clock. This is a fixed clock-origin correction inferred from metadata, consistent with a nine-hour timezone discrepancy but not independently verified by the dataset authors. No HR error, PPG values or reference project endpoints were used to choose it. The physiological alignment offset remains zero. The read-only preflight verifies the expected clock signature and at least one ECG-valid window per participant using the unchanged reference algorithm before training or output creation. The same helper is called during target processing. All input hashes are checked on reread. Recording-envelope support does not establish sample-level synchronization or R-peak accuracy. Ignore dataReceived, sensorTimestamp and the GW5 status field; missing numeric samples still break runs. Meta.csv is not needed for these endpoints and is not opened. No other sensor streams are read.
- Pair ENTER and EXIT by session, sort by timestamp and reject unmatched, overlapping or invalid intervals rather than inventing session boundaries. HF1: the owner diagnostic found one mismatched EXIT label in P13 (rest-1 ENTER, rest-2 EXIT, chronological pair 11 of 20, with a separate matching rest-2 pair at position 13). Only this observed full label/status pattern with positive pair durations and nonoverlapping intervals (touching boundaries allowed in HF2) is eligible for an in-memory EXIT relabel to rest-1. No timestamp, source file, participant, or interval is removed or modified. All other cases use the original strict parser. The raw event file is hashed before parsing. HF2 adds a read-only preflight of all expected Event.csv files before signal processing or output directory creation. Their hashes must match when read again during the run. HF1 refused equal timestamps even at adjacent session boundaries; HF2 permits equality only between an EXIT and the next ENTER, not within a session. The owner HF2 preflight confirmed three touching boundaries in P13. The correction is based on event metadata only, before L1 endpoint computation. Ignore event rows with other statuses. Each session has its own grid starting at ENTER, with full eight-second windows ending no later than EXIT. The two watches use the identical grid and ECG validity. Windows are half-open [start, end). No physiological offset adjustment or PPG inversion.
- Sort timestamped samples stably, drop invalid timestamps, average finite duplicate-timestamp samples per axis (all-missing remains missing). This uses phone timestamps even if they are repeated; no sensorTimestamp-based reconstruction. This choice may reduce ECG validity if phone timestamps are batched. Split runs at nonfinite samples or gaps greater than two nominal sampling intervals (small floating-point tolerance); require four seconds of nominal support for GalaxyPPG runs, including ECG. No gap filling across runs. Within a run, linearly interpolate to a nominal native-rate grid anchored at its first timestamp, then apply scipy resample_poly to PPG/ACC, default Kaiser window and zero padding. Interpolate the 25 Hz run to the session grid only within its support, not across run boundaries. Source uses its nominal native grid, with no minimum four-second rule. Process each uninterrupted run, not each window. Samples outside support remain NaN. A final source grid sample beyond raw support is not extrapolated. ACC is converted before processing: DaLiA unchanged, Galaxy E4 /64, GW5 /9.80665.
- Fourth-order Butterworth PPG bandpass 0.5–4 Hz at 25 Hz; third-order ECG bandpass 5–20 Hz at native rate. Use SOS zero-phase filtering with default padding. Too-short runs for filtering have no filtered output. No filtering across gaps.

## Reference and features
- ECG squared first difference (first sample zero), centered rectangular 150 ms smoothing, rounded to nearest sample; trailing 10 s empirical 95th percentile with available samples at the start. Peak threshold includes the current sample, and maxima must meet the height cutoff. scipy find_peaks applies the minimum spacing rounded upward. Move to the maximum absolute filtered ECG within 50 ms (rounded down); resolve close peaks by descending absolute amplitude, ties earlier. Use no external HR/IBI.
- ECG flat/saturation limits are not specified. Flag identical finite native-grid ECG samples sustained for at least 0.20 s, including constant runs, and identical samples sustained for at least 0.05 s at a run's observed minimum or maximum as possible clipping. No known ADC rail values are assumed. These operational rules may differ from the original implementation. Reject windows overlapping flagged intervals or lacking uninterrupted ECG coverage. The four-peak and RR criteria use only peaks inside the window; RR endpoints are inclusive. Reference HR is 60 / mean RR. ECG validity does not depend on PPG/ACC availability.
- Welch local peaks are identified on the full PSD and restricted to the inclusive band. Ties select the lower frequency. Refine the selected PPG peak with three-bin linear-power parabolic interpolation; ratio R21 uses unrefined peak heights and is NaN if a second peak is absent. SC and A_SC use sums of equally spaced PSD bins, inclusive bands, no fractional-bin integration; SE uses natural logs, zero-probability terms contribute zero. ACC peak is an unrefined local peak (no interpolation specified for it). Missing/undefined features remain NaN. Skewness and excess kurtosis use scipy bias=False; ACC axis SD uses population SD (ddof=0). Autocorrelation uses the dot product at each lag divided by the full zero-lag energy, no lag-specific renormalization. ACC magnitude is linearly detrended within the window. No additional amplitude normalization or activity selection.

## Score, threshold and endpoints
- Usable means ECG-valid and finite Welch HR. Label 1 means error strictly greater than 5 bpm. The liblinear model uses its default L2 penalty. Imputation and standardization are fitted on each training split only; all-missing training columns are retained and imputed to zero by SimpleImputer. Inner LOSO minimizes the unweighted mean of held-out participant log-loss values; fit uses equal weight per usable window. C ties choose the smaller C. Both classes must occur in every training split. Outer LOSO scores only the held-out participant; target scores use the full-source model, unchanged. No target labels enter fitting or threshold selection.
- Bisection on [0,1] targets mean per-participant coverage 0.8, absolute tolerance 0.001 (fraction). Stop if unattainable to that tolerance. Keep the closest visited coverage, then higher threshold on ties; include the endpoints. ECG-valid windows without HR or score remain rejected. Report E1 in percent and step in percentage points. E2 ranks usable scored windows by descending score, then ascending window time within participant clock, then participant ID. Use inverse participant ECG-valid count to select the nearest weighted coverage prefix (ties choose shorter prefix); recalculate equal total participant weight within the retained set for the left-continuous weighted empirical P90 (first cumulative weight reaching 0.9). Participants without any retained windows do not enter E2; participants without ECG-valid windows make E1 undefined and cause a stop. Do not tune these decisions to prior results.
- Stage counts are aggregate only. Chosen outer C values are reported as a histogram, not by participant. Feature counts are finite values among usable windows. Input hashes identify files read as required; no individual measurements or predictions are exported. No comparison with earlier results, no new CI or other secondary analysis.
'''


def sha(b):
    return hashlib.sha256(b).hexdigest()


def verify_lock():
    if sha(LOCK_PATH.read_bytes()) != LOCK:
        raise RuntimeError('ADDENDUM_L_SHA_MISMATCH')
    print('ADDENDUM_L_SHA_PASS=' + LOCK, flush=True)


class Reader:
    def __init__(self, root):
        self.root = root.resolve(strict=True)
        self.hashes = {}

    def read(self, rel):
        p = (self.root / rel).resolve(strict=True)
        if not p.is_relative_to(self.root):
            raise RuntimeError('INPUT_OUTSIDE_DATA_ROOT')
        key = p.relative_to(self.root).as_posix()
        # The audit hook also catches aliases resolving to forbidden names.
        for name in (str(rel), str(p)):
            audit('open', (name,))
        if key.casefold().endswith(('polarh10/acc.csv', 'e4/temp.csv')):
            raise PermissionError('UNAUTHORIZED_STREAM')
        b = p.read_bytes()
        h = sha(b)
        if key in self.hashes and self.hashes[key] != h:
            raise RuntimeError('INPUT_CHANGED_DURING_READ')
        self.hashes[key] = h
        return b

    def csv(self, rel, cols):
        return parse_csv(self.read(rel), cols)


def parse_csv(b, cols):
    return pd.read_csv(io.BytesIO(b), usecols=cols, encoding='utf-8-sig')


def load_pickle(b):
    d = pickle.loads(b, encoding='latin1')
    w = d['signal']['wrist']
    return (as_matrix(w['BVP'], 1), as_matrix(w['ACC'], 3),
            as_matrix(d['signal']['chest']['ECG'], 1))


def as_matrix(x, n):
    a = np.asarray(x, dtype=float)
    if n == 1:
        a = a.reshape(-1, 1)
    if a.ndim != 2 or a.shape[1] != n:
        raise ValueError('INVALID_SIGNAL_SHAPE')
    return a


def numeric_stream(df, tc, vc, scale, origin, unit=1.):
    t = (pd.to_numeric(df[tc], errors='coerce').to_numpy(dtype=float) - origin * (scale/1000.)) / scale
    a = df[list(vc)].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float) / unit
    a[~np.isfinite(a)] = np.nan
    good = np.isfinite(t)
    t, a = t[good], a[good]
    i = np.argsort(t, kind='stable')
    t, a = t[i], a[i]
    if len(t) and np.any(np.diff(t) == 0):
        g = pd.DataFrame(a).groupby(t, sort=True).mean()
        t, a = g.index.to_numpy(dtype=float), g.to_numpy(dtype=float)
    return t, a


# Exact event-label pattern observed in the owner's metadata-only diagnostic.
HF1_ENTER_LABELS = ('adaptation', 'baseline', 'tsst-prep', 'tsst-speech',
    'meditation-1', 'screen-reading', 'ssst-prep', 'ssst-sing', 'meditation-2',
    'keyboard-typing', 'rest-1', 'mobile-typing', 'rest-2', 'standing',
    'rest-3', 'walking', 'rest-4', 'jogging', 'rest-5', 'running')


def repair_p13_event_label(d, pid):
    # Do not relax the original parser globally. Require the complete observed
    # signature, strict alternation and positive, nonoverlapping intervals.
    if pid != 'P13' or len(d) != 40:
        return d, False
    if d['status'].tolist() != ['ENTER', 'EXIT'] * 20:
        return d, False
    timestamps = d['timestamp'].to_numpy(dtype=float)
    starts, ends = timestamps[::2], timestamps[1::2]
    if not np.all(np.isfinite(timestamps)) or not np.all(ends > starts):
        return d, False
    if not np.all(starts[1:] >= ends[:-1]):
        return d, False
    enters = tuple(d['session'].iloc[::2])
    exits = tuple(d['session'].iloc[1::2])
    expected_exits = list(HF1_ENTER_LABELS)
    expected_exits[10] = 'rest-2'
    if enters != HF1_ENTER_LABELS or exits != tuple(expected_exits):
        return d, False
    fixed = d.copy()
    fixed.iloc[21, fixed.columns.get_loc('session')] = 'rest-1'
    return fixed, True


def sessions(df, pid=None):
    d = df.copy()
    d['timestamp'] = pd.to_numeric(d['timestamp'], errors='raise')
    d['status'] = d['status'].astype(str).str.strip().str.upper()
    d = d[d['status'].isin(['ENTER', 'EXIT'])].sort_values('timestamp', kind='stable')
    if not len(d) or d['session'].isna().any() or not np.isfinite(d['timestamp']).all():
        raise ValueError('INVALID_EVENT_FILE')
    d, repaired = repair_p13_event_label(d, pid)
    origin = float(d['timestamp'].iloc[0])
    opened, intervals = {}, []
    for r in d.itertuples(index=False):
        key = r.session
        t = (float(r.timestamp) - origin) / 1000.
        if r.status == 'ENTER':
            if key in opened:
                raise ValueError('DUPLICATE_SESSION_ENTER')
            opened[key] = t
        else:
            if key not in opened or t <= opened[key]:
                raise ValueError('UNMATCHED_OR_INVALID_SESSION_EXIT')
            intervals.append((opened.pop(key), t))
    intervals.sort()
    if opened or any(b > c + EPS for (_, b), (c, _) in zip(intervals, intervals[1:])):
        raise ValueError('UNMATCHED_OR_OVERLAPPING_SESSION')
    if repaired:
        print('L1_HF2_EVENT_LABEL_REPAIR=P13_PAIR11_REST1_EXIT_REST2', flush=True)
    return origin, intervals


def grid_for(intervals):
    grids, starts, offsets = [], [], []
    pos = 0
    for lo, hi in intervals:
        count = max(0, int(math.floor((hi-lo)*FS + EPS*FS)))
        if count < N:
            continue
        t = lo + np.arange(count) / FS
        ix = np.arange(0, count-N+1, STRIDE, dtype=int)
        grids.append(t)
        starts.append(t[ix])
        offsets.append(pos + ix)
        pos += count
    if not grids:
        return np.empty(0), np.empty(0), np.empty(0, dtype=int)
    return np.concatenate(grids), np.concatenate(starts), np.concatenate(offsets)


def native_runs(t, a, fs, minimum):
    """Return independent finite native-rate runs; no extrapolation beyond last sample."""
    if len(t) != len(a) or (len(t)>1 and np.any(np.diff(t)<=0)):
        raise ValueError('INVALID_TIME_GRID')
    if not len(t):
        return
    good = np.all(np.isfinite(a), axis=1)
    idx = np.flatnonzero(good)
    if not len(idx):
        return
    breaks = np.flatnonzero((np.diff(idx) != 1) | (np.diff(t[idx]) > 2/fs + EPS)) + 1
    for group in np.split(idx, breaks):
        if not len(group):
            continue
        lo, hi = t[group[0]], t[group[-1]]
        if hi-lo+1/fs+EPS < minimum:
            continue
        n = int(math.floor((hi-lo)*fs + EPS*fs)) + 1
        x = lo + np.arange(n)/fs
        # Preserve exact values for genuinely regular native data.
        if n == len(group) and np.allclose(t[group], x, rtol=0, atol=EPS):
            y = a[group].copy()
        else:
            y = np.column_stack([np.interp(x, t[group], a[group,j]) for j in range(a.shape[1])])
        yield float(lo), y


def bandpass(a, fs, band, order):
    sos = signal.butter(order, band, btype='bandpass', fs=fs, output='sos')
    # Same default pad length used by scipy sosfiltfilt.
    pad = 3 * (2*len(sos)+1-min(np.sum(sos[:,2]==0), np.sum(sos[:,5]==0)))
    if len(a) <= pad:
        return None
    return signal.sosfiltfilt(sos, a, axis=0)


def align_stream(t, a, fs, grid, minimum, ppg=False):
    out = np.full((len(grid), a.shape[1]), np.nan)
    raw = np.full_like(out, np.nan) if ppg else None
    g = math.gcd(fs, FS)
    for lo, native in native_runs(t, a, fs, minimum):
        z = signal.resample_poly(native, FS//g, fs//g, axis=0)
        # Limit support to the native run and generated sample times.
        zt = lo + np.arange(len(z))/FS
        hi = min(lo + (len(native)-1)/fs, zt[-1])
        i, j = np.searchsorted(grid, [lo-EPS, hi+EPS], side='left')
        if j <= i:
            continue
        q = grid[i:j]
        if ppg:
            raw[i:j,0] = np.interp(q, zt, z[:,0])
            z = bandpass(z, FS, (0.5,4), 4)
            if z is None:
                continue
        for k in range(a.shape[1]):
            out[i:j,k] = np.interp(q, zt, z[:,k])
    return out, raw


def plateau_intervals(x, lo, fs):
    if not len(x):
        return np.empty((0,2))
    cuts = np.r_[0, np.flatnonzero(np.diff(x)!=0)+1, len(x)]
    lengths = np.diff(cuts)
    vals = x[cuts[:-1]]
    good = (lengths >= math.ceil(.20*fs)) | ((lengths >= math.ceil(.05*fs)) & ((vals==x.min()) | (vals==x.max())))
    return lo + np.column_stack((cuts[:-1][good], cuts[1:][good]))/fs


def ecg_peaks(x, fs):
    y = bandpass(x, fs, (5,20), 3)
    if y is None:
        return np.empty(0,dtype=int)
    d = np.diff(y, prepend=y[0])**2
    smooth = np.convolve(d, np.ones(max(1,round(.15*fs)))/max(1,round(.15*fs)), mode='same')
    threshold = .3 * pd.Series(smooth).rolling(round(10*fs), min_periods=1).quantile(.95).to_numpy()
    spacing = math.ceil(.30*fs)
    peaks = signal.find_peaks(smooth, height=threshold, distance=spacing)[0]
    radius = math.floor(.05*fs)
    moved = []
    for p in peaks:
        a,b = max(0,p-radius), min(len(y),p+radius+1)
        moved.append(a+int(np.argmax(np.abs(y[a:b]))))
    # Resolve collisions by amplitude, then time. Search only neighboring accepted peaks.
    import bisect
    keep = []
    for p in sorted(set(moved), key=lambda k: (-abs(y[k]),k)):
        i = bisect.bisect_left(keep,p)
        if (i and p-keep[i-1]<spacing) or (i<len(keep) and keep[i]-p<spacing):
            continue
        keep.insert(i,p)
    return np.asarray(keep,dtype=int)


def reference(t, a, fs, starts, minimum):
    ref = np.full(len(starts), np.nan)
    for lo, native in native_runs(t, a, fs, minimum):
        x = native[:,0]
        hi = lo + len(x)/fs
        i = np.searchsorted(starts, lo-EPS)
        j = np.searchsorted(starts, hi-8+EPS, side='right')
        if j<=i:
            continue
        peaks = lo + ecg_peaks(x,fs)/fs
        bad = plateau_intervals(x,lo,fs)
        for k in range(i,j):
            s = starts[k]
            if len(bad):
                q = np.searchsorted(bad[:,1],s+EPS,side='right')
                if q<len(bad) and bad[q,0]<s+8-EPS:
                    continue
            p = peaks[np.searchsorted(peaks,s-EPS):np.searchsorted(peaks,s+8-EPS)]
            if len(p)<4:
                continue
            rr=np.diff(p)
            med=np.median(rr)
            if np.all((rr>=.30-EPS)&(rr<=2+EPS)) and np.mean(np.abs(rr-med)<=.30*med+EPS)>=.80:
                ref[k]=60/rr.mean()
    return ref


def welch(x):
    return signal.welch(x, fs=FS, window='hann', nperseg=100, noverlap=75, nfft=4096, detrend='linear')


def ranked_peaks(f,p,lo,hi):
    ix = signal.find_peaks(p)[0]
    ix = ix[(f[ix]>=lo)&(f[ix]<=hi)&(p[ix]>0)&np.isfinite(p[ix])]
    return ix[np.lexsort((f[ix],-p[ix]))]


def concentration(f,p,peak):
    band=(f>=.5)&(f<=4)
    total=p[band].sum()
    return p[band & (np.abs(f-peak)<=.15)].sum()/total if total>0 else np.nan


def features(ppg,acc,raw):
    out=np.full(10,np.nan)
    if len(ppg)!=N or acc.shape!=(N,3) or not (np.isfinite(ppg).all() and np.isfinite(acc).all() and np.isfinite(raw).all()) or np.ptp(ppg)==0 or np.ptp(raw)==0:
        return np.nan,out
    f,p=welch(ppg)
    peaks=ranked_peaks(f,p,.7,3.5)
    if not len(peaks):
        return np.nan,out
    k=peaks[0]
    den=p[k-1]-2*p[k]+p[k+1]
    delta=np.clip(.5*(p[k-1]-p[k+1])/den,-1,1) if den!=0 else 0.
    fp=f[k]+delta*(f[1]-f[0])
    out[0]=concentration(f,p,fp)
    if len(peaks)>1:
        out[1]=p[peaks[1]]/p[k]
    v=p[(f>=.5)&(f<=4)]
    if v.sum()>0:
        prob=v/v.sum(); pos=prob>0
        out[2]=-np.sum(prob[pos]*np.log(prob[pos]))/np.log(len(v))
    out[3]=stats.skew(ppg,bias=False)
    out[4]=stats.kurtosis(ppg,fisher=True,bias=False)
    z=ppg-ppg.mean(); energy=np.dot(z,z)
    if energy>0:
        out[5]=max(np.dot(z[:-lag],z[lag:])/energy for lag in range(math.ceil(25*60/210),math.floor(25*60/40)+1))
    raw_mag=np.linalg.norm(acc,axis=1)
    mag=signal.detrend(raw_mag,type='linear')
    out[6]=np.sqrt(np.mean(mag**2))
    out[7]=np.std(acc,axis=0,ddof=0).max()
    af,ap=welch(mag)
    if np.ptp(raw_mag)>0 and np.ptp(mag)>0:
        aks=ranked_peaks(af,ap,.5,4)
        if len(aks):
            fa=af[aks[0]]
            out[8]=concentration(af,ap,fa)
            out[9]=min(abs(fp-fa),abs(fp-2*fa))
    out[~np.isfinite(out)]=np.nan
    return 60*fp,out


def make_arm(pid,starts,offsets,ref,ppg,raw,acc):
    hr=np.full(len(starts),np.nan)
    x=np.full((len(starts),10),np.nan)
    for i,k in enumerate(offsets):
        hr[i],x[i]=features(ppg[k:k+N,0],acc[k:k+N],raw[k:k+N,0])
    d=pd.DataFrame(x,columns=FEATURES)
    d['pid']=pid; d['time']=starts; d['ref']=ref; d['hr']=hr
    return d


def source_arm(pid, arrays):
    p,a,e=arrays
    grid,starts,offs=grid_for([(0,len(e)/700)])
    pp,raw=align_stream(np.arange(len(p))/64,p,64,grid,0,True)
    aa,_=align_stream(np.arange(len(a))/32,a,32,grid,0)
    ref=reference(np.arange(len(e))/700,e,700,starts,0)
    return make_arm(pid,starts,offs,ref,pp,raw,aa)


def polar_reference(ecg, origin, starts):
    # Fixed clock-origin correction; never search offsets or use HR agreement.
    et,ea=numeric_stream(ecg,'phoneTimestamp',['ecg'],1000,origin)
    require(len(et)>1 and len(starts)>0,'POLAR_EMPTY_TIMESTAMPS_OR_GRID')
    raw_support=(starts>=et[0]-EPS)&(starts+8<=et[-1]+EPS)
    aligned=et+POLAR_CLOCK_SHIFT_S
    corrected_support=(starts>=aligned[0]-EPS)&(starts+8<=aligned[-1]+EPS)
    # Fail closed if input differs from the observed dataset clock convention.
    require(not raw_support.any() and corrected_support.all(),
            'POLAR_CLOCK_SIGNATURE_MISMATCH')
    return reference(aligned,ea,130,starts,4)


def target_arm(pid, frames):
    origin,intervals=sessions(frames['event'], pid=pid)
    grid,starts,offs=grid_for(intervals)
    ref=polar_reference(frames['ecg'],origin,starts)
    arms=[]
    for kind,rate,scale,unit,col in [('e4',64,1e6,64.,'value'),('gw5',25,1000,9.80665,'ppg')]:
        pt,pa=numeric_stream(frames[kind+'p'],'timestamp',[col],scale,origin)
        at,aa=numeric_stream(frames[kind+'a'],'timestamp',['x','y','z'],scale,origin,unit)
        p,raw=align_stream(pt,pa,rate,grid,4,True)
        a,_=align_stream(at,aa,32 if kind=='e4' else 25,grid,4)
        arms.append(make_arm(pid,starts,offs,ref,p,raw,a))
    return arms


def target_frames(reader, base):
    return {k:reader.csv(base/f,cols) for k,f,cols in [
        ('event','Event.csv',['timestamp','session','status']),
        ('ecg','PolarH10/ECG.csv',['phoneTimestamp','ecg']),
        ('e4p','E4/BVP.csv',['timestamp','value']),
        ('e4a','E4/ACC.csv',['timestamp','x','y','z']),
        ('gw5p','GalaxyWatch/PPG.csv',['timestamp','ppg']),
        ('gw5a','GalaxyWatch/ACC.csv',['timestamp','x','y','z'])]}


def usable(d):
    return np.isfinite(d['ref'].to_numpy()) & np.isfinite(d['hr'].to_numpy())


def xy(d):
    m=usable(d)
    return d.loc[m,list(FEATURES)].to_numpy(), (np.abs(d.loc[m,'hr']-d.loc[m,'ref'])>5).astype(int).to_numpy(), d.loc[m,'pid'].to_numpy()


def prep(x):
    im=SimpleImputer(strategy='median',keep_empty_features=True)
    z=im.fit_transform(x)
    sc=StandardScaler().fit(z)
    return im,sc,sc.transform(z)


def transform(im,sc,x):
    return sc.transform(im.transform(x))


def fit_lr(x,y,c):
    if len(np.unique(y))!=2:
        raise RuntimeError('TRAINING_SPLIT_LACKS_BOTH_CLASSES')
    return LogisticRegression(C=c,solver='liblinear',max_iter=1000,random_state=SEED).fit(x,y)


def select_c(x,y,g):
    people=np.unique(g)
    if len(people)<2:
        raise RuntimeError('INSUFFICIENT_INNER_GROUPS')
    losses=np.zeros(len(CS))
    for pid in people:
        tr=g!=pid; va=~tr
        im,sc,z=prep(x[tr]); v=transform(im,sc,x[va])
        for j,c in enumerate(CS):
            model=fit_lr(z,y[tr],c)
            losses[j]+=log_loss(y[va],model.predict_proba(v),labels=[0,1])
    return CS[int(np.argmin(losses/len(people)))]


def score_source(d, progress=True):
    x,y,g=xy(d); ids=np.unique(d['pid'])
    if not np.array_equal(np.unique(g),ids):
        raise RuntimeError('SOURCE_PARTICIPANT_WITHOUT_USABLE_WINDOWS')
    scores=np.full(len(x),np.nan); choices=[]
    for k,pid in enumerate(ids,1):
        tr=g!=pid; va=~tr
        c=select_c(x[tr],y[tr],g[tr]); choices.append(c)
        im,sc,z=prep(x[tr]); model=fit_lr(z,y[tr],c)
        scores[va]=model.predict_proba(transform(im,sc,x[va]))[:,0]
        if progress:
            print(f'OUTER_LOSO={k}/{len(ids)}',flush=True)
    out=d.copy(); out['score']=np.nan; out.loc[usable(out),'score']=scores
    final_c=select_c(x,y,g)
    im,sc,z=prep(x); model=fit_lr(z,y,final_c)
    return out,(im,sc,model),choices,final_c


def score_target(d,model):
    im,sc,lr=model
    out=d.copy(); out['score']=np.nan
    # Score every HR-available window, including ECG-invalid ones; ECG never enters inference.
    m=np.isfinite(out['hr'].to_numpy())
    if m.any():
        out.loc[m,'score']=lr.predict_proba(transform(im,sc,out.loc[m,list(FEATURES)].to_numpy()))[:,0]
    return out


def valid_counts(d):
    ids=pd.Index(d['pid'].unique())
    counts=d.loc[np.isfinite(d['ref'])].groupby('pid').size().reindex(ids,fill_value=0)
    if not len(counts) or (counts==0).any():
        raise RuntimeError('PARTICIPANT_WITHOUT_ECG_VALID_WINDOWS')
    return counts


def coverage(d,tau):
    counts=valid_counts(d)
    m=usable(d)&np.isfinite(d['score'])&(d['score']>=tau)
    kept=d.loc[m].groupby('pid').size().reindex(counts.index,fill_value=0)
    return float((kept/counts).mean())


def threshold(d):
    counts=valid_counts(d); m=usable(d)&np.isfinite(d['score'])
    s=d.loc[m,'score'].to_numpy()
    w=(1/d.loc[m,'pid'].map(counts).to_numpy())/len(counts)
    ix=np.argsort(s,kind='stable'); s=s[ix]; w=w[ix]
    cum=np.r_[0.,np.cumsum(w)]
    def cv(t):
        return float(cum[-1]-cum[np.searchsorted(s,t,side='left')])
    lo,hi=0.,1.; candidates=[(lo,cv(lo)),(hi,cv(hi))]
    for _ in range(64):
        mid=(lo+hi)/2; c=cv(mid); candidates.append((mid,c))
        if abs(c-TARGET)<=.001:
            break
        if c>TARGET: lo=mid
        else: hi=mid
    tau,c=min(candidates,key=lambda v:(abs(v[1]-TARGET),-v[0]))
    if abs(c-TARGET)>.001+1e-12:
        raise RuntimeError('TARGET_COVERAGE_UNATTAINABLE_WITHIN_TOLERANCE')
    return tau


def e2(d):
    counts=valid_counts(d)
    ranked=d.loc[usable(d)&np.isfinite(d['score'])].sort_values(['score','time','pid'],ascending=[False,True,True],kind='stable')
    weights=1/ranked['pid'].map(counts).to_numpy()/len(counts)
    cum=np.r_[0.,np.cumsum(weights)]
    distance=np.abs(cum-TARGET)
    n=int(np.flatnonzero(distance<=distance.min()+1e-12)[0])
    if not n:
        raise RuntimeError('EMPTY_E2_RETAINED_SET')
    a=ranked.iloc[:n].copy()
    a['error']=np.abs(a['hr']-a['ref'])
    per=a.groupby('pid').size()
    a=a.sort_values('error',kind='stable')
    w=1/a['pid'].map(per).to_numpy()/len(per)
    k=min(len(a)-1,int(np.searchsorted(np.cumsum(w),.9-1e-12,side='left')))
    return float(a['error'].iloc[k]),n,float(cum[n]),len(per)


def summarize(arms,tau,choices,final_c):
    records=[]; counts=[]
    for name,d in arms.items():
        p90,n,share,npeople=e2(d)
        records.append({'arm_or_step':name,'E1':100*coverage(d,tau),'E2':p90})
        m=usable(d); valid=np.isfinite(d['ref']); hr=np.isfinite(d['hr']); score=np.isfinite(d['score'])
        c={'arm':name,'participants':d['pid'].nunique(),'windows':len(d),'ECG_valid_windows':int(valid.sum()),'windows_with_HR':int(hr.sum()),'usable_windows':int(m.sum()),'usable_scored_windows':int((m&score).sum()),'accepted_at_tau':int((m&score&(d['score']>=tau)).sum()),'tau':tau,'E2_retained_windows':n,'E2_coverage_percent':100*share,'E2_participants':npeople,'final_C':final_c}
        c.update({f'outer_C_{v:g}_count':choices.count(v) if name=='S' else 0 for v in CS})
        c.update({f'finite_{f}_usable':int(np.isfinite(d.loc[m,f]).sum()) for f in FEATURES})
        counts.append(c)
    levels={r['arm_or_step']:r for r in records}
    for name,hi,lo in [('cohort_step','T_E4','S'),('device_step','T_GW5','T_E4')]:
        records.append({'arm_or_step':name,**{k:levels[hi][k]-levels[lo][k] for k in ('E1','E2')}})
    return pd.DataFrame(records),pd.DataFrame(counts)


def require(cond,msg):
    if not cond:
        raise AssertionError(msg)


def synth_signals(duration, rate_ppg, rate_acc, rate_ecg, bad=False, phase=0.):
    t=np.arange(int(duration*rate_ppg))/rate_ppg
    # Alternating regimes, including intentionally erroneous spectral HR.
    phase_wave=2*np.pi*(1.2*t + (0.9*np.maximum(t-duration/2,0) if bad else 0.))
    p=(np.sin(phase_wave+phase)+.18*np.sin(2*phase_wave+.4)+.08*np.sin(2*np.pi*2.8*t))[:,None]
    t=np.arange(int(duration*rate_acc))/rate_acc
    a=np.column_stack((.12*np.sin(2*np.pi*1.8*t+phase), .08*np.cos(2*np.pi*.9*t), 1+.1*np.sin(2*np.pi*1.8*t)))
    t=np.arange(int(duration*rate_ecg))/rate_ecg
    # Broad, biphasic QRS-like pulse every 5/6 seconds; baseline is non-flat.
    q=((t-.4+5/12)%(5/6))-5/12
    e=(np.exp(-.5*(q/.014)**2)-.35*np.exp(-.5*((q-.025)/.014)**2)+.01*np.sin(2*np.pi*.35*t))[:,None]
    return p,a,e


def frame_bytes(df):
    return df.to_csv(index=False).encode('utf-8')


def synth_frames(duration=48, gap=False):
    epoch=1700000000000
    p,a,e=synth_signals(duration,64,32,130,True)
    q,b,_=synth_signals(duration,25,25,130,True,.1)
    def sf(x,fs,scale,columns,unit):
        ts=(epoch/1000)*scale+np.rint(np.arange(len(x))*scale/fs)
        d=pd.DataFrame(x*unit,columns=columns)
        d['timestamp']=ts
        return d
    ev=pd.DataFrame({'timestamp':[epoch,epoch+duration*1000], 'session':['test','test'],'status':['ENTER','EXIT']})
    # Galaxy fixture has a separate +9 h clock and sufficient recording envelope.
    ec=sf(np.vstack([e,e[-1:]]),130,1000,['ecg'],1).rename(columns={'timestamp':'phoneTimestamp'})
    ec['phoneTimestamp'] -= int(POLAR_CLOCK_SHIFT_S*1000)
    gw=sf(q,25,1000,['ppg'],1)
    if gap:
        gw=gw[~((gw.timestamp>=epoch+16000)&(gw.timestamp<epoch+24000))]
    frames={'event':ev,'ecg':ec,'e4p':sf(p,64,1e6,['value'],1), 'e4a':sf(a,32,1e6,['x','y','z'],64), 'gw5p':gw,'gw5a':sf(b,25,1000,['x','y','z'],9.80665)}
    return {k:parse_csv(frame_bytes(v),list(v.columns)) for k,v in frames.items()}


def check_hf1():
    # Synthetic clocks and the observed label structure, not real event data.
    labels = [label for label in HF1_ENTER_LABELS for _ in range(2)]
    clean = pd.DataFrame({'timestamp': 1700000000000 + np.arange(40)*120000,
                         'session': labels, 'status': ['ENTER', 'EXIT']*20})
    wrong = clean.copy()
    wrong.loc[21, 'session'] = 'rest-2'
    original = wrong.copy(deep=True)
    origin, expected = sessions(clean)
    actual_origin, actual = sessions(wrong, pid='P13')
    require(actual_origin == origin and actual == expected and len(actual) == 20,
            'HF1 all 20 intervals exactly preserved')
    require(wrong.equals(original), 'HF1 original event frame unchanged')
    require(all(np.array_equal(x,y) for x,y in zip(grid_for(actual), grid_for(expected))),
            'HF1 window grid exactly preserved')
    require(sessions(clean, pid='P13') == (origin, expected), 'HF1 clean P13 unchanged')
    require(sessions(clean, pid='P14') == (origin, expected), 'HF1 other participant unchanged')
    def rejected(frame, pid):
        try:
            sessions(frame, pid=pid)
        except ValueError:
            return
        raise AssertionError('HF1 unexpected malformed event accepted')
    rejected(wrong, 'P14')
    rejected(wrong, None)
    wrong2 = wrong.copy(); wrong2.loc[23, 'session'] = 'rest-3'
    rejected(wrong2, 'P13')
    wrong3 = wrong.copy(); wrong3.loc[21, 'timestamp'] = wrong3.loc[20, 'timestamp']
    rejected(wrong3, 'P13')
    wrong4 = clean.copy(); wrong4.loc[21, 'session'] = 'rest-3'
    rejected(wrong4, 'P13')
    wrong5 = wrong.drop(index=39)
    rejected(wrong5, 'P13')
    wrong6 = wrong.copy(); wrong6.loc[21, 'status'] = 'ENTER'
    rejected(wrong6, 'P13')
    print('CHECK_PASS=HF1_EXACT_P13_EVENT_REPAIR_AND_STRICT_REFUSALS', flush=True)
    # Touching EXIT / next ENTER is legal; same-time ENTER / EXIT is not.
    touching=wrong.copy(); touching.loc[22,'timestamp']=touching.loc[21,'timestamp']
    clean_touch=touching.copy(); clean_touch.loc[21,'session']='rest-1'
    require(sessions(touching,pid='P13')==sessions(clean_touch,pid='P13'), 'HF2 touching boundary intervals')
    require(all(np.array_equal(x,y) for x,y in zip(grid_for(sessions(touching,pid='P13')[1]),grid_for(sessions(clean_touch,pid='P13')[1]))), 'HF2 touching window grid')
    reverse=wrong.copy(); reverse.loc[22,'timestamp']=reverse.loc[21,'timestamp']-1
    rejected(reverse,'P13')
    rejected(touching,'P14')
    print('CHECK_PASS=HF2_TOUCHING_BOUNDARY_AND_STRICT_REFUSALS',flush=True)
    class SyntheticReader:
        def __init__(self,bad=False):
            self.bad=bad; self.paths=[]
        def csv(self,rel,cols):
            self.paths.append(rel)
            require(rel.name=='Event.csv','preflight signal read')
            pid=rel.parent.name
            if pid=='P13': return reverse.copy() if self.bad else touching.copy()
            return clean.copy()
    sr=SyntheticReader(); preflight_events(sr)
    require(len(sr.paths)==23,'preflight count')
    sr=SyntheticReader(True)
    try: preflight_events(sr)
    except ValueError as exc: require('EVENT_PREFLIGHT_FAILED_P13' in str(exc),'preflight failure marker')
    else: raise AssertionError('preflight accepted malformed events')
    require(len(sr.paths)==12,'preflight stop before signal processing')
    print('CHECK_PASS=HF2_METADATA_ONLY_PREFLIGHT',flush=True)


def check():
    # Tests deliberately use no real data or project reference outputs. All fixtures are in memory.
    def ok(name):
        print('CHECK_PASS='+name,flush=True)
    for opener in (lambda p:open(p,'rb'),lambda p:os.open(p,os.O_RDONLY),lambda p:Path(p).open('rb')):
        for p in ('synthetic/HR.csv','synthetic/iBi.CsV.bak'):
            try:
                opener(p)
            except PermissionError as exc:
                require('L1_FORBIDDEN' in str(exc),'wrong guard exception')
            else:
                raise AssertionError('forbidden open allowed')
    ok('AUDIT_GUARD')
    p,a,e=synth_signals(64,64,32,700,True)
    obj={'signal':{'wrist':{'BVP':p,'ACC':a},'chest':{'ECG':e}}}
    arr=load_pickle(pickle.dumps(obj))
    require(np.array_equal(arr[1],a),'DaLiA g changed')
    require(sha(b'abc')=='ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad','SHA256')
    ok('PICKLE_AND_HASH')
    d=source_arm('S0',arr)
    require(len(d)==29,'source schedule')
    require(np.isfinite(d.ref).sum()>=25,'ECG reference availability')
    require(np.nanmax(np.abs(d.ref-72))<1.0,'ECG known HR')
    require(abs(d.hr.iloc[3]-72)<1.0 and abs(d.hr.iloc[-4]-126)<1.0,'Welch known HR')
    require(np.isfinite(d.loc[3,list(FEATURES)].to_numpy(dtype=float)).all(),'ten finite features')
    require(0<d.SC.iloc[3]<1 and 0<=d.SE.iloc[3]<=1 and 0<=d.R21.iloc[3]<=1,'spectral bounds')
    require(0<d.A_RMS.iloc[3]<.3 and 0<d.A_SDMAX.iloc[3]<.3,'ACC in g')
    h,f=features(np.ones(N),np.ones((N,3)),np.ones(N))
    require(np.isnan(h) and np.isnan(f).all(),'constant PPG guard')
    ok('SOURCE_PREPROCESS_ECG_WELCH_TEN_FEATURES')
    # Verify native clocks, same schedule, sensor units and a target missing-output interval.
    frames=synth_frames(gap=True)
    origin,ints=sessions(frames['event'])
    require(ints==[(0.,48.)],'session pairing')
    t,aa=numeric_stream(frames['e4a'],'timestamp',['x','y','z'],1e6,origin,64)
    t2,bb=numeric_stream(frames['gw5a'],'timestamp',['x','y','z'],1000,origin,9.80665)
    require(abs(np.median(np.linalg.norm(aa,axis=1))-1)<.03 and abs(np.median(np.linalg.norm(bb,axis=1))-1)<.03,'target unit conversion')
    e4,gw=target_arm('Ptest',frames)
    require(len(e4)==21 and len(gw)==21,'paired schedules')
    require(np.array_equal(e4.time,gw.time) and np.allclose(e4.ref,gw.ref,equal_nan=True),'paired ECG')
    require(np.isfinite(e4.ref).sum()>=18 and np.nanmax(np.abs(e4.ref-72))<1.5,'target reference known HR')
    require(np.isfinite(e4.hr).sum()>=19 and np.isfinite(gw.hr).sum()<np.isfinite(e4.hr).sum(),'gap rejected')
    require(np.isnan(gw.loc[gw.time==16,'hr']).all() and np.isfinite(gw.loc[gw.time==16,'ref']).all(),'missing output denominator')
    # Duplicate timestamps, disorder, nonnumeric values and explicit gap split.
    dup=pd.DataFrame({'timestamp':[80,0,0,40,400], 'ppg':[3,1,3,2,4]})
    dt,da=numeric_stream(dup,'timestamp',['ppg'],1000,0)
    require(np.allclose(dt,[0,.04,.08,.4]) and np.allclose(da[:,0],[2,2,3,4]),'duplicate handling')
    require(len(list(native_runs(dt,da,25,0)))==2,'native gap handling')
    ok('TARGET_PARSING_TIMESTAMPS_UNITS_PAIRED_GAPS')
    # Flat ECG, interrupted ECG, and separate session grids.
    eflat=e.copy(); eflat[700*8:700*10]=0
    starts=np.array([0.,8.,16.]); tt=np.arange(len(e))/700
    rr=reference(tt,eflat,700,starts,0)
    require(np.isnan(rr[1]),'flat segment rejected')
    mask=~((tt>=9)&(tt<10))
    rr=reference(tt[mask],e[mask],700,starts,0)
    require(np.isnan(rr[1]),'ECG gap rejected')
    grid,st,off=grid_for([(0.,10.),(30.,40.)])
    require(np.array_equal(st,[0.,2.,30.,32.]) and np.array_equal(off,[0,50,250,300]),'session boundaries')
    ok('REFERENCE_VALIDITY_AND_SESSION_BOUNDARIES')
    # Multiple genuinely signal-derived participants, with independent source fits.
    # Vary phase to avoid ties at the threshold; 4 participants, 100+ windows each.
    people=[]
    for i in range(4):
        ar=synth_signals(224,64,32,700,True,i*.37)
        people.append(source_arm('S'+str(i),ar))
    src=pd.concat(people,ignore_index=True)
    # Add an undefined feature in the synthetic training fixture, exercising imputation.
    src.loc[src.index[::17],'R21']=np.nan
    src.loc[src.index[::31],'A_DIST']=np.nan
    sx,sy,sg=xy(src)
    require(set(sy)=={0,1},'synthetic labels')
    s,model,choices,c=score_source(src,progress=False)
    require(len(choices)==4 and set(choices)<=set(CS) and c in CS,'nested CV choices')
    require(np.isfinite(s.loc[usable(s),'score']).all(),'OOF completeness')
    require(((s.loc[usable(s),'score']>=0)&(s.loc[usable(s),'score']<=1)).all(),'probability range')
    # Explicit train-only imputation check, including an entirely missing feature.
    im,sc,z=prep(np.array([[1.,np.nan],[3.,np.nan],[np.nan,np.nan]]))
    require(np.allclose(im.statistics_,[2,0]) and np.isfinite(transform(im,sc,np.array([[100.,np.nan]]))).all(),'train-only median imputation')
    ok('NESTED_LOSO_IMPUTATION_STANDARDIZATION_LOGISTIC')
    tau=threshold(s)
    require(abs(coverage(s,tau)-.8)<=.001,'frozen tau')
    # Scores on target cannot change when its ECG labels change.
    t4=score_target(e4,model); tg=score_target(gw,model)
    alt=e4.copy(); alt['ref']=np.nan
    require(np.allclose(t4.score,score_target(alt,model).score,equal_nan=True),'target inference independent of ECG')
    ends,counts=summarize({'S':s,'T_E4':t4,'T_GW5':tg},tau,choices,c)
    require(len(ends)==5 and len(counts)==3,'output schema')
    require(np.allclose(ends.loc[3,['E1','E2']].to_numpy(dtype=float),ends.loc[1,['E1','E2']].to_numpy(dtype=float)-ends.loc[0,['E1','E2']].to_numpy(dtype=float)),'cohort contrast')
    require(np.allclose(ends.loc[4,['E1','E2']].to_numpy(dtype=float),ends.loc[2,['E1','E2']].to_numpy(dtype=float)-ends.loc[1,['E1','E2']].to_numpy(dtype=float)),'device contrast')
    # Unequal participant counts: E1 = (1 + 0.5)/2, not 3/5.
    fixture=pd.DataFrame({'pid':['A','B','B','B','B'],'time':[0,0,2,4,6], 'ref':[72]*5,'hr':[73,74,75,np.nan,100],'score':[.9,.9,.9,np.nan,.1]})
    require(abs(coverage(fixture,.5)-.75)<1e-12,'participant weighting E1')
    val,n,share,npers=e2(fixture)
    require(n==3 and abs(share-.75)<1e-12 and val==3 and npers==2,'E2 weighted nearest prefix and P90')
    require('pid' not in ends.columns and 'pid' not in counts.columns,'aggregate only')
    # Exercise CSV and JSON output serialization without writing files.
    require(len(pd.read_csv(io.StringIO(ends.to_csv(index=False))))==5,'aggregate serialization')
    require(json.loads(json.dumps({'sha':sha(b'fixture')}))['sha']==sha(b'fixture'),'run-info serialization')
    ok('FROZEN_THRESHOLD_TARGET_INFERENCE_WEIGHTED_ENDPOINTS_AGGREGATE_OUTPUT')
    check_hf1()
    check_hf3()
    print('SYNTHETIC_TESTS=12/12_PASS',flush=True)
    print('L1_COMPLETE',flush=True)


def check_hf3():
    f=synth_frames(gap=True)
    origin,intervals=sessions(f['event'])
    _,starts,_=grid_for(intervals)
    t,a=numeric_stream(f['ecg'],'phoneTimestamp',['ecg'],1000,origin)
    original=f['ecg'].copy(deep=True)
    require(not np.isfinite(reference(t,a,130,starts,4)).any(),'HF3 uncorrected ECG has no support')
    r=polar_reference(f['ecg'],origin,starts)
    require(np.array_equal(r,reference(t-32400,a,130,starts,4),equal_nan=True),'HF3 exact correction')
    require(np.isfinite(r).sum()>=18 and np.nanmax(np.abs(r-72))<1.5,'HF3 known HR')
    require(f['ecg'].equals(original),'HF3 raw frame unchanged')
    for extra in (-32400,32400):
        wrong=original.copy(); wrong['phoneTimestamp']+=extra*1000
        try: polar_reference(wrong,origin,starts)
        except AssertionError as exc: require(str(exc)=='POLAR_CLOCK_SIGNATURE_MISMATCH','HF3 unexpected exception')
        else: raise AssertionError('HF3 wrong clock accepted')
    print('CHECK_PASS=HF3_FIXED_POLAR_CLOCK_AND_WRONG_CLOCK_REFUSAL',flush=True)
    class SyntheticReader:
        def __init__(self,bad=False): self.bad=bad; self.paths=[]
        def csv(self,rel,cols):
            self.paths.append(rel)
            require(rel.name in ('Event.csv','ECG.csv'),'HF3 preflight other stream')
            if rel.name=='Event.csv': return f['event'].copy()
            out=f['ecg'].copy()
            if self.bad and rel.parent.parent.name=='P13': out['ecg']=0.
            return out
    reader=SyntheticReader(); preflight_ecg(reader)
    require(len(reader.paths)==46,'HF3 preflight file count')
    reader=SyntheticReader(True)
    try: preflight_ecg(reader)
    except RuntimeError as exc: require(str(exc)=='ECG_PREFLIGHT_NO_VALID_WINDOWS_P13','HF3 zero validity marker')
    else: raise AssertionError('HF3 zero validity accepted')
    require(len(reader.paths)==24,'HF3 zero-valid stop')
    print('CHECK_PASS=HF3_ECG_PREFLIGHT_AND_ZERO_VALID_REFUSAL',flush=True)


def preflight_events(reader):
    # Only the allowed event metadata is opened; no signal streams or outputs.
    for i in range(2,25):
        pid=f'P{i:02d}'
        rel=Path('GalaxyPPG_zenodo14635823/Dataset')/pid/'Event.csv'
        d=reader.csv(rel,['timestamp','session','status'])
        d['timestamp']=pd.to_numeric(d['timestamp'],errors='raise')
        d['status']=d['status'].astype(str).str.strip().str.upper()
        d=d[d['status'].isin(['ENTER','EXIT'])].sort_values('timestamp',kind='stable')
        if pid=='P13':
            t=d['timestamp'].to_numpy(dtype=float)
            alternating=d['status'].tolist()==['ENTER','EXIT']*20
            expected_exits=list(HF1_ENTER_LABELS); expected_exits[10]='rest-2'
            signature=(tuple(d['session'].iloc[::2])==HF1_ENTER_LABELS and
                       tuple(d['session'].iloc[1::2])==tuple(expected_exits))
            positive=alternating and bool(np.all(t[1::2]>t[::2]))
            touching=int(np.sum(t[2::2]==t[1:-1:2])) if alternating else -1
            nonoverlap=alternating and bool(np.all(t[2::2]>=t[1:-1:2]))
            print(f'P13_PREFLIGHT alternating={alternating} signature={signature} positive={positive} nonoverlap={nonoverlap} touching_boundaries={touching}',flush=True)
        try:
            _, intervals=sessions(d,pid=pid)
        except ValueError as exc:
            raise ValueError(f'EVENT_PREFLIGHT_FAILED_{pid}: {exc}') from exc
        if not intervals:
            raise ValueError(f'EMPTY_EVENT_INTERVALS_{pid}')
        print(f'EVENT_PREFLIGHT={i-1}/23 {pid} sessions={len(intervals)}',flush=True)
    print('EVENT_PREFLIGHT_PASS=23/23',flush=True)


def preflight_ecg(reader):
    # Read ECG and event data only; no features, HR error or model fitting.
    total=0; valid=0
    for i in range(2,25):
        pid=f'P{i:02d}'
        base=Path('GalaxyPPG_zenodo14635823/Dataset')/pid
        event=reader.csv(base/'Event.csv',['timestamp','session','status'])
        ecg=reader.csv(base/'PolarH10/ECG.csv',['phoneTimestamp','ecg'])
        origin,intervals=sessions(event,pid=pid)
        _,starts,_=grid_for(intervals)
        try:
            ref=polar_reference(ecg,origin,starts)
        except AssertionError as exc:
            raise RuntimeError(f'ECG_PREFLIGHT_FAILED_{pid}: {exc}') from exc
        n=int(np.isfinite(ref).sum())
        print(f'ECG_PREFLIGHT={i-1}/23 {pid} windows={len(starts)} valid={n}',flush=True)
        if n==0:
            raise RuntimeError(f'ECG_PREFLIGHT_NO_VALID_WINDOWS_{pid}')
        total+=len(starts); valid+=n
    print(f'POLAR_CLOCK_SHIFT_S={POLAR_CLOCK_SHIFT_S:g}',flush=True)
    print(f'ECG_PREFLIGHT_TOTAL_WINDOWS={total} VALID={valid}',flush=True)
    print('ECG_PREFLIGHT_PASS=23/23',flush=True)


def run(data):
    begin=time.perf_counter()
    root=Path('outputs/H06_L1')
    if root.exists() or root.is_symlink():
        raise FileExistsError('OUTPUT_DIRECTORY_ALREADY_EXISTS')
    if root.parent.is_symlink() or not root.parent.is_dir():
        raise RuntimeError('OUTPUTS_PARENT_MISSING_OR_SYMLINK')
    reader=Reader(data)
    preflight_events(reader)
    preflight_ecg(reader)
    # Exclusive directory creation is the one-time-run gate. A failed run leaves the directory
    # as evidence and must not be silently resumed or overwritten.
    root.mkdir(exist_ok=False)
    (root/'DECISIONS.md').write_text(DECISIONS,encoding='utf-8')
    sources=[]; targets4=[]; targets5=[]
    for i in range(1,16):
        pid=f'S{i}'
        p=Path('PPG-DaLiA_UCI495/inner_data/PPG_FieldStudy')/pid/(pid+'.pkl')
        sources.append(source_arm(pid,load_pickle(reader.read(p))))
        print(f'SOURCE_PREPROCESS={i}/15',flush=True)
    src=pd.concat(sources,ignore_index=True)
    del sources
    print('STAGE=NESTED_LOSO_SOURCE',flush=True)
    src,model,choices,c=score_source(src)
    tau=threshold(src)
    print('STAGE=SOURCE_MODEL_AND_THRESHOLD_FROZEN',flush=True)
    for i in range(2,25):
        pid=f'P{i:02d}'
        base=Path('GalaxyPPG_zenodo14635823/Dataset')/pid
        a,b=target_arm(pid,target_frames(reader,base))
        targets4.append(a); targets5.append(b)
        print(f'TARGET_PREPROCESS={i-1}/23',flush=True)
    # Check every expected participant is represented, rather than silently dropping short sessions.
    t4=pd.concat(targets4,ignore_index=True); t5=pd.concat(targets5,ignore_index=True)
    del targets4,targets5
    require(src.pid.nunique()==15 and t4.pid.nunique()==23 and t5.pid.nunique()==23,'EXPECTED_PARTICIPANTS_MISSING')
    require(np.array_equal(t4.pid,t5.pid) and np.array_equal(t4.time,t5.time) and np.allclose(t4.ref,t5.ref,equal_nan=True),'TARGET_PAIRING_MISMATCH')
    print('STAGE=TARGET_INFERENCE_AND_ENDPOINTS',flush=True)
    ends,counts=summarize({'S':src,'T_E4':score_target(t4,model),'T_GW5':score_target(t5,model)},tau,choices,c)
    expected_reads=15+23*6
    require(len(reader.hashes)==expected_reads,'UNEXPECTED_INPUT_FILE_COUNT')
    ends.to_csv(root/'l1_endpoints.csv',index=False,float_format='%.15g')
    counts.to_csv(root/'l1_stage_counts.csv',index=False,float_format='%.15g')
    info={'status':'COMPLETE','analysis':'EXPLORATORY_POST_RESULTS','addendum_sha256':LOCK,'script_sha256':sha(Path(__file__).read_bytes()),'input_sha256_relative_to_data':reader.hashes,'input_files':len(reader.hashes),'runtime_seconds':time.perf_counter()-begin,'versions':{'python':sys.version.split()[0],'numpy':np.__version__,'scipy':scipy.__version__,'pandas':pd.__version__,'scikit-learn':sklearn.__version__},'offset_seconds':0,'polar_clock_shift_seconds':POLAR_CLOCK_SHIFT_S,'E1_units':'percent (steps: percentage points)','E2_units':'bpm','agreement_verdict':'NOT_EVALUATED_NO_PROJECT_RESULTS'}
    (root/'run_info.json').write_text(json.dumps(info,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print('AGGREGATE_OUTPUTS=4',flush=True)
    print('L1_COMPLETE',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='mode',required=True)
    sub.add_parser('check')
    r=sub.add_parser('run'); r.add_argument('--data',type=Path,required=True)
    q=sub.add_parser('preflight'); q.add_argument('--data',type=Path,required=True)
    a=p.parse_args()
    verify_lock()
    if a.mode=='check':
        check()
    elif a.mode=='preflight':
        reader=Reader(a.data)
        preflight_events(reader)
        preflight_ecg(reader)
    else:
        run(a.data)


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        print(f'L1_STOP={type(exc).__name__}: {exc}',file=sys.stderr,flush=True)
        raise
