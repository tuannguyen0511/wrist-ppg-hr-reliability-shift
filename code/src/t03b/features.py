"""MOSCATO_ADAPT [OPS] and Deep PPG FFT grid. No third-party source code used."""
from __future__ import annotations
import numpy as np
from scipy import signal, stats
from common import MOS_NAMES

FS=25; WINDOW_N=200; FFT_N=6400; FFT_BINS=1025

def bp25(x,low,high,order):
    z=signal.butter(order,[low,high],btype='bandpass',fs=FS,output='sos')
    return signal.sosfiltfilt(z,np.asarray(x,dtype=np.float64),axis=0)

def zscore(a):
    a=np.asarray(a,dtype=float);sd=np.std(a)
    return (a-a.mean())/sd if sd>1e-14 else np.zeros_like(a)

def frequency_power(w):
    f,p=signal.welch(w,fs=FS,window='hann',nperseg=100,noverlap=75,nfft=4096,detrend='linear')
    return f,p

def spectral_values(w):
    f,p=frequency_power(w)
    band=(f>=.5)&(f<=8.0)
    full=np.sum(p[band]);val={'RelPower':np.nan,'SNR':np.nan}
    if full<=1e-30:return val
    val['RelPower']=float(np.sum(p[(f>=1.)&(f<=2.25)])/full)
    peaks,_=signal.find_peaks(p)
    peaks=peaks[band[peaks]]
    if not len(peaks):return val
    q=peaks[np.argmax(p[peaks])];dom=f[q]
    dominant=band & ((np.abs(f-dom)<=.15)|(np.abs(f-2*dom)<=.15))
    part=np.sum(p[dominant]);rest=full-part
    val['SNR']=float(10*np.log10(part/rest)) if part>0 and rest>0 else np.nan
    return val

def pulses_from_window(w):
    """Peaks -> intervening minima -> completely enclosed foot-to-foot pulses [OPS]."""
    w=np.asarray(w,dtype=np.float64)
    if len(w)!=WINDOW_N or not np.all(np.isfinite(w)):return []
    sd=np.std(w)
    if sd<1e-12:return []
    pk,_=signal.find_peaks(w,distance=int(np.ceil(FS*60/210)),prominence=.25*sd)
    feet=[]
    for a,b in zip(pk[:-1],pk[1:]):
        feet.append(a+int(np.argmin(w[a:b+1])))
    feet=np.unique(np.asarray(feet,dtype=int))
    result=[]
    for a,b in zip(feet[:-1],feet[1:]):
        if b>a+2 and a>=0 and b<len(w):result.append((w[a:b+1],(b-a)/FS))
    return result

def pulse_metrics(p):
    w,seconds=p;z=zscore(w)
    if np.std(z)<1e-10:return None
    h,_=np.histogram(z,bins=np.linspace(-4,4,17))
    prob=h/h.sum() if h.sum() else np.zeros_like(h,dtype=float)
    prob=prob[prob>0]
    pe,_=signal.find_peaks(z,prominence=.1)
    # Rate per sample interval, including zero crossing at sign change.
    return {
       'Entropy':float(-np.sum(prob*np.log(prob))) if len(prob) else np.nan,
       'Kurtosis':float(stats.kurtosis(z,fisher=True,bias=False)) if len(z)>3 else np.nan,
       'Skewness':float(stats.skew(z,bias=False)) if len(z)>2 else np.nan,
       'ZR':float(np.mean(np.signbit(z[:-1])!=np.signbit(z[1:]))) if len(z)>1 else np.nan,
       'Width':float(seconds),
       'MedianPulse':float(np.median(z)),
       'Npeaks':float(len(pe)),
       'ZDR':float(np.mean(np.signbit(np.diff(z)[:-1])!=np.signbit(np.diff(z)[1:]))) if len(z)>2 else np.nan,
    }

def sigsim(pulses):
    v=[]
    for raw,sec in pulses:
        w=zscore(raw)
        w=signal.resample(w,50)
        v.append(zscore(w))
    corr=[]
    for a,b in zip(v[:-1],v[1:]):
        if np.std(a)>1e-12 and np.std(b)>1e-12:
            corr.append(float(np.corrcoef(a,b)[0,1]))
    return float(np.mean(corr)) if corr else np.nan

def feature_window(ppg,acc_mag_filtered):
    """Filter PPG before calling. All 13 Director-enumerated SQI names are returned."""
    values={x:np.nan for x in MOS_NAMES}
    m=np.asarray(acc_mag_filtered,float).ravel()
    if len(m)==WINDOW_N and np.all(np.isfinite(m)):
        values['Peak2peakACC']=float(np.ptp(m))
        values['MeanACC']=float(np.mean(m))
    pulses=pulses_from_window(ppg)
    if len(pulses)<2:return values
    pm=[pulse_metrics(p) for p in pulses]
    pm=[p for p in pm if p is not None]
    if len(pm)<2:return values
    for key in pm[0]:
        val=np.array([x[key] for x in pm])
        values[key]=float(np.nanmedian(val)) if np.any(np.isfinite(val)) else np.nan
    values['SigSim']=sigsim(pulses)
    values.update(spectral_values(ppg))
    return values

def subject_moscato(bvp25,acc25,nwin):
    ppg=bp25(bvp25,.5,8.,2)
    mag=np.linalg.norm(np.asarray(acc25,dtype=float),axis=1)
    amag=bp25(mag,.025,10.,4)
    out=[]
    for i in range(nwin):
        a=50*i;b=a+200
        if b>len(ppg) or b>len(amag):raise RuntimeError('MOSCATO_WINDOW_OUT_OF_BOUNDS:'+str(i))
        out.append(feature_window(ppg[a:b],amag[a:b]))
    return out

def fft_grid(x):
    """0, 1/1600, ... 4 Hz, computed by rFFT(6400) and bins 0..1024."""
    x=np.asarray(x,dtype=np.float64)
    if x.shape!=(4,WINDOW_N):raise RuntimeError('CNN_INPUT_SHAPE_FAIL')
    z=np.abs(np.fft.rfft(x,n=FFT_N,axis=1))[:,:FFT_BINS]
    mu=np.mean(z,axis=1,keepdims=True);sd=np.std(z,axis=1,keepdims=True)
    z=(z-mu)/np.maximum(sd,1e-12)
    if z.shape!=(4,1025) or not np.all(np.isfinite(z)):raise RuntimeError('CNN_FFT_GRID_FAIL')
    return z.astype(np.float32)

def subject_fft(bvp25,acc25,nwin):
    # Reuse the T03 25 Hz output convention, including the whole-session PPG filter.
    ppg=bp25(bvp25,.5,4.,4)
    out=np.empty((nwin,4,FFT_BINS),dtype=np.float32)
    for i in range(nwin):
        a=50*i;b=a+WINDOW_N
        if b>len(ppg) or b>len(acc25):raise RuntimeError('CNN_WINDOW_OUT_OF_BOUNDS:'+str(i))
        x=np.vstack([ppg[a:b],np.asarray(acc25[a:b],dtype=float).T])
        out[i]=fft_grid(x)
    return out
