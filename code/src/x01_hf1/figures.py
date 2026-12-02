"""Plot only existing X01-HF1 table fields; color-blind-safe PDF and 600-dpi PNG."""
from __future__ import annotations
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core import require
BLUE='#0072B2';ORANGE='#D55E00';GREEN='#009E73';DARK='#303030'

def plot(out,tables):
 out.mkdir(parents=True,exist_ok=True)
 if 'X1_cohort_contrasts.csv' in tables:
  data=tables['X1_cohort_contrasts.csv'];d=data[(data.sensitivity=='MAIN')&(data.arm=='WELCH')]
  f,ax=plt.subplots(1,2,figsize=(12,5))
  for i,ep in enumerate(('E1','E2')):
   z=d[d.endpoint==ep];y=np.arange(len(z));v=z.value.to_numpy(float)
   ax[i].errorbar(v,y,xerr=np.array([v-z.ci_low.to_numpy(float),z.ci_high.to_numpy(float)-v]),fmt='o',color=BLUE,capsize=2)
   ax[i].set_yticks(y,z.contrast);ax[i].axvline(0,color=DARK,linestyle='--');ax[i].set_xlabel('Difference of cohort contrasts ('+('pp' if ep=='E1' else 'bpm')+')')
   ax[i].set_title('X1 '+ep+'; n = 15 DaLiA, 23 GalaxyPPG subjects')
  f.tight_layout();f.savefig(out/'X1_activity_standardisation.pdf');f.savefig(out/'X1_activity_standardisation.png',dpi=600);plt.close(f)
 if 'X2_reliability_10bins.csv' in tables:
  d=tables['X2_reliability_10bins.csv'];f,axes=plt.subplots(1,2,figsize=(11,4.8))
  for ax,arm in zip(axes,('WELCH','CNN')):
   for name,col in [('S',BLUE),('T_E4',ORANGE),('T_GW5',GREEN)]:
    z=d[(d.arm==arm)&(d.dataset==name)].dropna(subset=['mean_predicted_error_probability','observed_error_frequency'])
    ax.plot(z.mean_predicted_error_probability,z.observed_error_frequency,'o-',label=name,color=col,ms=3)
   ax.plot([0,1],[0,1],'--',color=DARK,lw=1);ax.set(xlim=(0,1),ylim=(0,1),xlabel='Predicted error probability',ylabel='Observed error frequency',title=arm+'; 10 bins')
  axes[0].legend();f.tight_layout();f.savefig(out/'X2_reliability.pdf');f.savefig(out/'X2_reliability.png',dpi=600);plt.close(f)
 if 'X3_feature_shift_per_group.csv' in tables:
  d=tables['X3_feature_shift_per_group.csv'];f,ax=plt.subplots(1,2,figsize=(11,5),sharey=True)
  for axis,g in zip(ax,('STATIONARY','WALKING')):
   z=d[d.group==g];v=z.smd_gw5_minus_e4.to_numpy(float);y=np.arange(len(z))
   axis.errorbar(v,y,xerr=[v-z.ci_low.to_numpy(float),z.ci_high.to_numpy(float)-v],fmt='o',color=BLUE,capsize=2)
   axis.set_yticks(y,z.feature);axis.axvline(0,color=DARK,linestyle='--');axis.set(title=g,xlabel='GW5 − E4 SMD (unitless)')
  f.suptitle('X3 paired COMBINED features; 95% subject-bootstrap CI; n = 23 subjects');f.tight_layout();f.savefig(out/'X3_feature_shift_by_group.pdf');f.savefig(out/'X3_feature_shift_by_group.png',dpi=600);plt.close(f)
 if 'X5_results.csv' in tables:
  d=tables['X5_results.csv'];f,ax=plt.subplots(1,2,figsize=(12,4.5))
  for i,ep in enumerate(('E1','E2')):
   z=d[d.endpoint==ep];x=np.arange(len(z));v=z.value.to_numpy(float)
   ax[i].errorbar(x,v,yerr=[v-z.ci_low.to_numpy(float),z.ci_high.to_numpy(float)-v],fmt='o',color=BLUE,capsize=3)
   ax[i].plot(x,z.frozen_value,'x',color=ORANGE,label='Frozen G3 value')
   ax[i].set_xticks(x,[f'{a}:{b}' for a,b in zip(z.scenario,z.device)],rotation=45,ha='right')
   ax[i].set(ylabel='Coverage (pp)' if ep=='E1' else 'P90 HR error (bpm)',title=ep+'; n = 23 subjects');ax[i].grid(axis='y',alpha=.2)
  ax[0].legend();f.suptitle('X5 exploratory oracle / transfer (95% subject-bootstrap CI)');f.tight_layout();f.savefig(out/'X5_oracle_transfer.pdf');f.savefig(out/'X5_oracle_transfer.png',dpi=600);plt.close(f)
 pdf=list(out.glob('*.pdf'));png=list(out.glob('*.png'))
 require(len(pdf)==len(png) and len(pdf)>=2,'X01_HF1_FIGURE_COUNT_FAIL')
 for p in pdf:require(p.read_bytes().startswith(b'%PDF-'),'X01_HF1_INVALID_PDF')
 print('X01_HF1_FIGURE_PASS pdf='+str(len(pdf))+' png600='+str(len(png)),flush=True)
 return len(pdf)
