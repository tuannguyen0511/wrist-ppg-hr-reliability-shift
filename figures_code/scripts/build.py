#!/usr/bin/env python3
import argparse, csv, json, math, re, sys, hashlib
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.text import Text
from PIL import Image
from ieee_plot_style import apply_ieee_style, IEEEFigureStyle, PALETTE
P=argparse.ArgumentParser(); P.add_argument('--input',required=True,type=Path); P.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]); args=P.parse_args()
I=args.input.resolve(); O=args.output.resolve()
for d in ('figures','figure_data','tables'): (O/d).mkdir(parents=True,exist_ok=True)
apply_ieee_style(IEEEFigureStyle(width='two-column',font_size=8,tick_size=8,legend_size=8,font_family=('DejaVu Sans',)))
mpl.rcParams.update({'mathtext.fontset':'dejavusans','axes.unicode_minus':True,'savefig.dpi':600,'pdf.fonttype':42,'svg.fonttype':'path','axes.grid':False})
C=['#0B5CAD','#B64040','#0F766E']; M=['o','s','^']; LS=['-','--','-.']; EX='EXPLORATORY_POST_G3'; CO='CONFIRMATORY_G3'; PS='PRESPECIFIED_SECONDARY'; NV='NOT_VERIFIED'
FROZEN='T04_HF6/endpoints_primary.csv'; GRID='T04_HF6/grid_81.csv'; T1='T05/T1_cohorts_windows.csv'; T3='T05/T3_secondary_all_scores.csv'; BEL='X06_C/endpoints_zero.csv'; BG='X06_CB/grid_81.csv'; S8='T05_HF2/S8_EXPLORATORY_POST_G3.csv'; S9='T05_HF2/S9_EXPLORATORY_POST_G3.csv'; S11='T05_HF2/S11_EXPLORATORY_POST_G3.csv'; B1='X04/B_contrasts.csv'; BS='X04/B_sensitivity.csv'; WA='X04/availability_summary.csv'; WBL='X06_CB/b1_wesad.csv'
CACHE={}; TRACE={}; facts=[]; qa=[]; CURRENT=''; table_checks=[]; table_fields={}
KEYS=['scope','sensitivity','source_table','dataset','device','cohort','arm','method','score','endpoint','quantity','contrast','level','scenario','delta_e4_s','delta_gw5_s','target_coverage','seed','stage']
def rows(f,**kw):
 if f not in CACHE:
  with (I/'data'/f).open(newline='',encoding='utf-8-sig') as h:
   CACHE[f]=[dict(r,_file=f,_line=i) for i,r in enumerate(csv.DictReader(h),2)]
 return [r for r in CACHE[f] if all(r.get(k)==str(w) for k,w in kw.items())]
def one(f,**kw):
 r=rows(f,**kw); assert len(r)==1,(f,kw,len(r)); return r[0]
def number(x):
 try:
  z=float(x);return z if math.isfinite(z) else None
 except (ValueError,TypeError):return None
def rec(r,col,tag='',factor=1,dec=None,output_row='',output_col=''):
 raw=r[col]; n=number(raw); val=n*factor if n is not None else raw
 display=(f'{val:.{dec}f}' if dec is not None and n is not None else (raw if factor==1 else str(val)))
 entry={'item':tag,'source_file':'data/'+r['_file'],'row_key':json.dumps({k:r[k] for k in KEYS if r.get(k) not in ('',None)},ensure_ascii=False,sort_keys=True),'csv_record':r['_line'],'column':col,'source_value':raw,'factor':factor,'value':repr(val) if n is not None else val,'decimals':'' if dec is None else dec,'display':display,'output_row':output_row,'output_column':output_col}
 TRACE.setdefault(CURRENT,[]).append(entry)
 return val,display

def v(r,col,tag='',factor=1):
 z,_=rec(r,col,tag,factor);assert isinstance(z,float),(r['_file'],r['_line'],col,z);return z
def label(r,col,dec,tag=''):
 return rec(r,col,tag,dec=dec)[1]
def write_csv(p,rs,fields=None):
 if not rs: raise ValueError(str(p))
 with p.open('w',newline='',encoding='utf-8') as h:
  w=csv.DictWriter(h,fieldnames=fields or list(rs[0]),lineterminator='\n');w.writeheader();w.writerows(rs)
def use(name):
 global CURRENT;CURRENT=name;TRACE.setdefault(name,[])
def panel(ax,text):ax.text(0,1.055,text,transform=ax.transAxes,ha='left',va='bottom',fontweight='bold',fontsize=8,clip_on=False)
def grid(ax,axis='x'):ax.set_axisbelow(True);ax.grid(axis=axis,alpha=.65,lw=.45)
def zero(ax):ax.axvline(0,color='.45',lw=.7,zorder=0)
def err(ax,r,y,cols=('value','ci_low','ci_high'),idx=0,tag='',hollow=False):
 vals=[rec(r,c,tag)[0] for c in cols];
 if not all(isinstance(a,float) for a in vals):
  ax.text(.98,y,'NA',transform=ax.get_yaxis_transform(),ha='right',va='center',color='black');return
 z,l,h=vals; assert l<=h
 ax.plot([l,h],[y,y],color=C[idx],lw=1.15,solid_capstyle='round');ax.plot([l,l],[y-.035,y+.035],color=C[idx],lw=.7);ax.plot([h,h],[y-.035,y+.035],color=C[idx],lw=.7)
 ax.plot(z,y,marker=M[idx],mfc='white' if hollow else C[idx],mec=C[idx],mew=.85,ms=4.2,ls='none',zorder=4)
DISPLAY={'S':'DaLiA (source)','T_E4':'GalaxyPPG E4','T_GW5':'GalaxyPPG GW5','E4':'GalaxyPPG E4','GW5':'GalaxyPPG GW5','L0':'All activities','L1':'Shared activities','L2':'Shared, reweighted','L0−L2':'All minus reweighted','B1 MAIN':'WESAD vs DaLiA, stationary','B1 STEADY':'same, steady-state','B2 MAIN':'GalaxyPPG E4 vs WESAD, stationary'}
METHOD={'NONE':'No filter','ACC':'Accelerometer only','PPG_SQI':'PPG quality index','COMBINED':'Combined','MOSCATO_ADAPT':'Adapted Moscato'}
def yl(ax,labels):ax.set_yticks(range(len(labels)),[DISPLAY.get(t,t) for t in labels]);ax.set_ylim(len(labels)-.55,-.55)
def legend_handles(names=('Welch','CNN')):return [Line2D([0],[0],marker=M[i],color=C[i],ls='none',ms=4.5,label=n) for i,n in enumerate(names)]
def save(fig,name):
 fig.canvas.draw(); rend=fig.canvas.get_renderer(); W,H=fig.canvas.get_width_height(); bad=[]; smallest=100
 # Matplotlib creates out-of-view tick labels but does not render them.
 suppressed=set()
 for ax in fig.axes:
  for axis,lim in [(ax.xaxis,ax.get_xlim()),(ax.yaxis,ax.get_ylim())]:
   for tick in axis.get_major_ticks()+axis.get_minor_ticks():
    if not min(lim)-1e-9<=tick.get_loc()<=max(lim)+1e-9:suppressed.update((id(tick.label1),id(tick.label2)))
 for t in fig.findobj(Text):
  if not t.get_visible() or not t.get_text().strip() or id(t) in suppressed: continue
  smallest=min(smallest,t.get_fontsize()); b=t.get_window_extent(rend)
  if b.x0 < -1 or b.y0 < -1 or b.x1 > W+1 or b.y1 > H+1:bad.append((t.get_text(),tuple(round(q,1) for q in b.bounds)))
 assert smallest>=8,(name,smallest)
 assert not bad,(name,bad)
 stem=O/'figures'/name
 # Exact nominal dimensions: do not use helper's tight bounding box export.
 fig.savefig(stem.with_suffix('.pdf'));fig.savefig(stem.with_suffix('.svg'))
 fig.savefig(stem.with_suffix('.png'),dpi=600)
 with Image.open(stem.with_suffix('.png')) as im:
  im.convert('RGB').save(stem.with_suffix('.tiff'),compression='tiff_lzw',dpi=(600,600));im.convert('L').save(stem.with_name(name+'_gray').with_suffix('.png'),dpi=(600,600))
 qa.append({'figure':name,'width_in':fig.get_figwidth(),'height_in':fig.get_figheight(),'minimum_font_pt':smallest,'text_outside_canvas':bad,'axes_limits':[{'x':list(ax.get_xlim()),'y':list(ax.get_ylim())} for ax in fig.axes]})
 plt.close(fig); print('RENDERED',name,flush=True)

# F3 first: independent panel scales; 81 numeric labels and CI mark per panel.
use('F3');fig,axs=plt.subplots(2,2,figsize=(7.16,6.45));fig.subplots_adjust(left=.085,right=.963,bottom=.095,top=.91,wspace=.26,hspace=.45)
cm=LinearSegmentedColormap.from_list('printgray',['#fafafa','#bdbdbd','#343434']);scales=[]
for j,ep in enumerate(['E1','E2']):
 for k,q in enumerate(['delta_cohort','delta_device']):
  ax=axs[j,k];rr=rows(GRID,arm='WELCH',method='COMBINED',endpoint=ep,quantity=q);assert len(rr)==81
  a=np.zeros((9,9)); sig=np.zeros((9,9),bool); recs={}
  for r in rr:
   x=int(v(r,'delta_gw5_s',ep+q));y=int(v(r,'delta_e4_s',ep+q)); a[y+4,x+4]=v(r,'value',ep+q);lo=v(r,'ci_low',ep+q);hi=v(r,'ci_high',ep+q);sig[y+4,x+4]=(lo>0 or hi<0);recs[y+4,x+4]=r
  lo_r=min(rr,key=lambda r:float(r['value']));hi_r=max(rr,key=lambda r:float(r['value']));low=v(lo_r,'value','scale_min');high=v(hi_r,'value','scale_max');scales.append((ep,q,low,high));norm=Normalize(low,high)
  im=ax.pcolormesh(np.arange(-4.5,5,1),np.arange(-4.5,5,1),a,cmap=cm,norm=norm,shading='flat',rasterized=False);ax.set_aspect('auto')
  for iy in range(9):
   for ix in range(9):
    x=ix-4;y=iy-4;val=a[iy,ix];rgba=cm(norm(val));col='white' if sum(np.array(rgba[:3])*[.299,.587,.114])<.46 else '#111111'
    txt=label(recs[iy,ix],'value',1,ep+q+' cell');ax.text(x,y+.16,txt,ha='center',va='center',fontsize=8,color=col)
    if sig[iy,ix]:ax.plot(x,y-.25,marker='o',mfc='none',mec=col,mew=.7,ms=2.6,ls='none')
  ax.set(xticks=range(-4,5),yticks=range(-4,5),xlabel='GW5 timing shift (s)',ylabel='E4 timing shift (s)')
  ax.set_xticks(np.arange(-4.5,5,1),minor=True);ax.set_yticks(np.arange(-4.5,5,1),minor=True);ax.grid(which='minor',color='white',alpha=.55,lw=.25);ax.tick_params(which='minor',bottom=False,left=False);ax.tick_params(length=2,pad=2);panel(ax,f'({chr(97+j*2+k)}) '+('Coverage: ' if ep=='E1' else 'P90 error: ')+('ΔCohort' if k==0 else 'ΔDevice')+' ('+('pp' if ep=='E1' else 'bpm')+')')
  cb=fig.colorbar(im,ax=ax,orientation='horizontal',fraction=.055,pad=.20,aspect=35,ticks=[low,high]);cb.solids.set_rasterized(False);cb.ax.set_xticklabels([label(lo_r,'value',3,'scale minimum label'),label(hi_r,'value',3,'scale maximum label')]);cb.ax.tick_params(length=2,pad=1)
fig.text(.5,.019,'○  95% CI excludes zero; independent grayscale scales',ha='center',fontsize=8)
save(fig,'F3_timing_robustness')

# F6 merged, all three evidence groups.  Use two axes per endpoint, separate discriminators.
def activity(ax,ep):
 for ai,arm in enumerate(['WELCH','CNN']):
  off=(-.17,.17)[ai]
  for j,lev in enumerate(['L0','L1','L2','L0−L2']):
   if j<3:r=one(S8,source_table='X1_levels',sensitivity='MAIN',arm=arm,level=lev,endpoint=ep,quantity='delta_cohort')
   else:r=one(S8,source_table='X1_cohort_contrasts',sensitivity='MAIN',arm=arm,endpoint=ep,contrast='L0_minus_L2_delta_cohort')
   err(ax,r,j+off,idx=ai,tag=ep+arm+lev)
  r=one(S8,source_table='X1_81point_ranges',sensitivity='MAIN',arm=arm,level='L2',endpoint=ep,quantity='delta_cohort');a=v(r,'min_over_81',ep+arm+' L2 range');b=v(r,'max_over_81',ep+arm+' L2 range');ax.plot([a,b],[2+(-.33,.33)[ai]]*2,color='.43',lw=2.2,marker='|',ms=3.5,solid_capstyle='butt',zorder=3)
 yl(ax,['L0','L1','L2','L0−L2']);zero(ax);grid(ax);ax.set_xlabel('ΔCohort '+('coverage (pp)' if ep=='E1' else 'P90 error (bpm)'));ax.margins(x=.12)
def disc(ax):
 for i,d in enumerate(['S','T_E4','T_GW5']):
  for ai,arm in enumerate(['WELCH','CNN']):err(ax,one(S9,source_table='X2_discrimination',dataset=d,arm=arm),i+(-.13,.13)[ai],('auroc','auroc_ci_low','auroc_ci_high'),ai,tag=d+arm)
 yl(ax,['S','E4','GW5']);ax.set(xlim=(0,1.02),xticks=[0,.5,1],xlabel='AUROC');grid(ax)
def delta_auc(ax):
 for i,arm in enumerate(['WELCH','CNN']):err(ax,one(S9,source_table='X2_delta_device_paired',arm=arm),i,('delta_device_auroc','ci_low','ci_high'),i,tag=arm)
 yl(ax,['Welch','CNN']);zero(ax);grid(ax);ax.set_xlabel('Paired ΔAUROC');ax.set_xlim(-.125,.02);ax.set_xticks([-.1,-.05,0])
def cal(ax,field='slope'):
 for i,d in enumerate(['S','T_E4','T_GW5']):
  for ai,arm in enumerate(['WELCH','CNN']):
   r=one(S9,source_table='X2_calibration',dataset=d,arm=arm);z=v(r,field,d+arm);ax.plot(z,i+(-.13,.13)[ai],marker=M[ai],mfc=C[ai],mec=C[ai],ls='none',ms=4.2)
 yl(ax,['S','E4','GW5']);ax.set_xlabel('Calibration '+field);grid(ax)
 if field=='slope':ax.set_xlim(0,1.05);ax.set_xticks([0,.5,1]);ax.axvline(1,color='.55',ls=':',lw=.8)
 else:ax.axvline(0,color='.55',ls=':',lw=.8);ax.set_xlim(-3,0.25)
def wesad(ax,ep):
 for ai,arm in enumerate(['WELCH','CNN']):
  for j,(file,con,sens) in enumerate([(B1,'B1','MAIN'),(BS,'B1','STEADY'),(B1,'B2','MAIN')]):
   r=one(file,arm=arm,endpoint=ep,contrast=con,delta_e4_s=0,sensitivity=sens);err(ax,r,j+(-.13,.13)[ai],('point','ci_low','ci_high'),ai,tag=ep+arm+con+sens)
 yl(ax,['B1 MAIN','B1 STEADY','B2 MAIN']);zero(ax);grid(ax);ax.set_xlabel('Coverage contrast (pp)' if ep=='E1' else 'P90 error contrast (bpm)');ax.margins(x=.13)
use('F6');fig=plt.figure(figsize=(7.16,7.85))
# Manual geometry gives long labels their own margins.
for j,ep in enumerate(['E1','E2']):
 ax=fig.add_axes([.25+j*.49,.78,.22,.12]);activity(ax,ep);panel(ax,f'({chr(97+j)}) Activity standardisation')
for j,(fn,arg,heading) in enumerate([(disc,None,'Discrimination'),(delta_auc,None,'Paired device difference')]):
 ax=fig.add_axes([.25+j*.49,.59,.22,.12]);fn(ax);panel(ax,f'({chr(99+j)}) {heading}')
ax=fig.add_axes([.25,.40,.70,.12]);cal(ax,'slope');panel(ax,'(e) Calibration slope')
for j,ep in enumerate(['E1','E2']):
 ax=fig.add_axes([.25+j*.49,.065,.22,.22]);wesad(ax,ep);ax.set_yticks(range(3),['WESAD vs DaLiA,\nstationary','same, steady-state','GalaxyPPG E4 vs\nWESAD, stationary']);panel(ax,f'({chr(102+j)}) Stationary '+('coverage' if j==0 else 'P90 error'))
fig.legend(handles=legend_handles()+[Line2D([0],[0],color='.55',lw=2.5,label='Reweighted: 81-point range')],loc='upper center',bbox_to_anchor=(.5,.985),ncol=2,frameon=False,columnspacing=1.2)
save(fig,'F6_merged_EXPLORATORY_POST_G3')

# F2: levels and contrasts in distinct axes; title-free.
use('F2');fig,axs=plt.subplots(2,2,figsize=(7.16,3.2));fig.subplots_adjust(left=.255,right=.97,top=.80,bottom=.16,wspace=.47,hspace=.9)
for i,ep in enumerate(['E1','E2']):
 unit='pp' if ep=='E1' else 'bpm';ax=axs[i,0];bx=axs[i,1]
 for j,q in enumerate(['S','T_E4','T_GW5']):err(ax,one(FROZEN,endpoint=ep,quantity=q),j,idx=j,tag=ep+q)
 yl(ax,['S','T_E4','T_GW5']);ax.set_xlabel('Coverage (%)' if ep=='E1' else 'P90 absolute HR error (bpm)');ax.set_xlim(0,100 if ep=='E1' else 70);grid(ax);panel(ax,['(a) Coverage levels','(c) Error levels'][i])
 for j,q in enumerate(['delta_cohort','delta_device','delta_total']):err(bx,one(FROZEN,endpoint=ep,quantity=q),j,idx=j,tag=ep+q)
 yl(bx,['ΔCohort','ΔDevice','ΔTotal']);zero(bx);grid(bx);th=10 if ep=='E1' else 2
 for t in [-th,th]:bx.axvline(t,color='.4',ls='--',lw=.75,zorder=0)
 bx.set_xlabel(f'Contrast ({unit})');bx.margins(x=.13);panel(bx,['(b) Coverage contrasts','(d) Error contrasts'][i])
fig.legend(handles=[Line2D([0],[0],color='.4',ls='--',label='Practical thresholds (±10 pp; ±2 bpm)'),Line2D([0],[0],color='.3',marker='o',ls='-',label='Point and 95% CI',ms=4)],loc='upper center',bbox_to_anchor=(.5,.985),ncol=2)
save(fig,'F2_primary_decomposition')

# F1: scripted vector schematic. No numerical outcomes.
use('F1');fig=plt.figure(figsize=(7.16,2.8));ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
nd=label(one(T1,dataset='DaLiA',device='S'),'subjects',0,'DaLiA n');ng=label(one(T1,dataset='GalaxyPPG',device='T_E4'),'subjects',0,'Galaxy n');nw=label(one(WA,arm='WELCH',cohort='T_WESAD',delta_e4_s=0,sensitivity='MAIN'),'n_subjects',0,'WESAD n')
def box(x,y,w,h,head,body,edge='#4d596a',face='#f5f7f9'):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.005,rounding_size=.01',edgecolor=edge,facecolor=face,lw=.9));ax.text(x+w/2,y+h-.035,head,ha='center',va='top',fontsize=8,fontweight='bold');ax.text(x+w/2,y+h-.105,body,ha='center',va='top',fontsize=8,linespacing=1.16)
def arrow(a,b,ls='-'):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=9,lw=.9,color='#414b59',linestyle=ls))
box(.025,.51,.305,.42,'DaLiA (source)  |  n = '+nd,'Empatica E4; RespiBAN ECG\nNested leave-one-subject-out')
box(.025,.16,.305,.25,'Frozen model and threshold','Final model + threshold τ\nFrozen for target data',face='#e9f0f8')
arrow((.177,.505),(.177,.42))
box(.465,.48,.51,.45,'GalaxyPPG  |  n = '+ng,'Same participants, time and activity\nPolar H10 reference ECG')
box(.477,.50,.20,.19,'GalaxyPPG E4','Empatica E4',face='white');box(.761,.50,.202,.19,'GalaxyPPG GW5','Galaxy Watch 5',face='white')
arrow((.68,.58),(.757,.58));ax.text(.719,.625,'ΔDevice',ha='center',fontsize=8)
arrow((.334,.61),(.474,.61));ax.text(.404,.61,'ΔCohort',ha='center',va='center',fontsize=8,bbox=dict(facecolor='white',edgecolor='none',pad=.9))
arrow((.334,.32),(.46,.49),ls='--')
box(.465,.16,.51,.25,'WESAD  |  n = '+nw,'Empatica E4 + RespiBAN ECG\nWESAD − DaLiA; GalaxyPPG E4 − WESAD')
arrow((.334,.225),(.46,.225),ls='--')
ax.text(.50,.105,'Welch × Combined; CNN; BeliefPPG; WESAD comparisons (stationary)',ha='center',va='center',fontsize=8)
ax.text(.50,.035,'ΔTotal = GalaxyPPG GW5 − DaLiA   |   Solid: design contrasts; dashed: frozen model transfer',ha='center',va='center',fontsize=8)
save(fig,'F1_study_design')

# F4 risk-coverage. Preserve NA tails in source; marker at target 0.8.
use('F4');fig,ax=plt.subplots(figsize=(3.5,3.15));fig.subplots_adjust(left=.20,right=.96,bottom=.16,top=.73)
for i,(name,f,kw) in enumerate([('S','T03/risk_coverage_source.csv',dict(scope='ALL',method='COMBINED')),('T_E4','T04/risk_coverage_galaxy.csv',dict(device='T_E4',arm='WELCH',method='COMBINED')),('T_GW5','T04/risk_coverage_galaxy.csv',dict(device='T_GW5',arm='WELCH',method='COMBINED'))]):
 rr=sorted(rows(f,**kw),key=lambda r:float(r['target_coverage']));assert len(rr)==41;xx=[];yy=[]
 for r in rr:
  x=rec(r,'actual_coverage',name,factor=100)[0];y=rec(r,'p90_bpm',name)[0];t=v(r,'target_coverage',name);xx.append(x if isinstance(x,float) else np.nan);yy.append(y if isinstance(y,float) else np.nan)
  if abs(t-.8)<1e-10 and isinstance(x,float) and isinstance(y,float):ax.plot(x,y,marker=M[i],color=C[i],ms=5,ls='none',zorder=5)
 ax.plot(xx,yy,label=DISPLAY[name],color=C[i],ls=LS[i],marker=M[i],markevery=5,ms=3,lw=1.2)
ax.axvline(80,color='.45',ls=':',lw=.8);ax.set(xlim=(59,101),ylim=(0,None),xlabel='Actual retained coverage (%)',ylabel='P90 absolute HR error (bpm)');ax.set_xticks([60,70,80,90,100]);grid(ax,'both');fig.legend(loc='upper center',bbox_to_anchor=(.52,.98),ncol=1,columnspacing=1.2,handlelength=2.0)
save(fig,'F4_risk_coverage')

# F5 secondary forest: fixed order; no unavailable point omitted.
use('F5');fig,axs=plt.subplots(1,2,figsize=(7.16,6.3));fig.subplots_adjust(left=.40,right=.97,bottom=.10,top=.88,wspace=.30); labs=[]
for j,ep in enumerate(['E1','E2']):
 ax=axs[j];y=0
 for arm in ['WELCH','CNN']:
  for meth in ['NONE','ACC','PPG_SQI','COMBINED','MOSCATO_ADAPT']:
   for k,q in enumerate(['delta_cohort','delta_device']):
    r=one(GRID,arm=arm,method=meth,endpoint=ep,quantity=q,delta_e4_s=0,delta_gw5_s=0);err(ax,r,y,idx=k,tag=arm+meth+q); 
    if j==0:labs.append(f'{arm.title() if arm=="WELCH" else arm} / {METHOD[meth]} / '+('ΔCohort' if k==0 else 'ΔDevice'))
    y+=1
   if y<20:ax.axhline(y-.5,color='.88',lw=.5,zorder=0)
 yl(ax,labs if j==0 else ['']*20);zero(ax);grid(ax);ax.set_xlabel('Contrast ('+('pp' if ep=='E1' else 'bpm')+')');panel(ax,f'({chr(97+j)}) '+('Coverage' if j==0 else 'P90 error'));ax.margins(x=.15)
fig.legend(handles=legend_handles(('ΔCohort','ΔDevice')),loc='upper center',bbox_to_anchor=(.62,.988),ncol=2)
save(fig,'F5_secondary_forest')

# F7 coefficient panels; no source reliability-bin coordinates supplied.
use('F7');fig,axs=plt.subplots(2,2,figsize=(7.16,4.6));fig.subplots_adjust(left=.255,right=.97,top=.82,bottom=.14,wspace=1.15,hspace=.74)
for ax,fn,arg,p in zip(axs.flat,[disc,delta_auc,cal,cal],[None,None,'slope','intercept'],['(a) Discrimination','(b) Paired device difference','(c) Calibration slope','(d) Calibration intercept']):
 fn(ax) if arg is None else fn(ax,arg);panel(ax,p)
fig.legend(handles=legend_handles(),loc='upper center',bbox_to_anchor=(.60,.92),ncol=2)
save(fig,'F7_discrimination_calibration_EXPLORATORY_POST_G3')

# F8 Oracle and transfer as in prior design, with separate units.
use('F8');fig,axs=plt.subplots(2,2,figsize=(7.16,4.5));fig.subplots_adjust(left=.255,right=.97,top=.82,bottom=.17,wspace=1.15,hspace=.75)
for j,d in enumerate(['T_E4','T_GW5']):
 r=one(S11,source_table='X5_results',scenario='ORACLE',device=d,endpoint='E2');fr=one(S8,source_table='X1_levels',sensitivity='MAIN',arm='WELCH',level='L0',endpoint='E2',quantity=d)
 err(axs[0,0],fr,j-.13,idx=0,tag=d+' frozen');assert abs(float(fr['value'])-float(r['frozen_value']))<1e-9;err(axs[0,0],r,j+.13,idx=1,tag=d+' oracle')
 err(axs[0,1],r,j-.13,('frozen_auroc','frozen_auroc_ci_low','frozen_auroc_ci_high'),0,tag=d+' frozen');err(axs[0,1],r,j+.13,('auroc','auroc_ci_low','auroc_ci_high'),1,tag=d+' oracle')
for ax,txt,p in zip(axs[0],['P90 absolute HR error (bpm)','AUROC'],['(a) Absolute error','(b) Discrimination']):yl(ax,['T_E4','T_GW5']);ax.set_xlabel(txt);panel(ax,p);grid(ax)
axs[0,0].set_xlim(0,None);axs[0,1].set_xlim(0,1.02)
for ax,ep,p in zip(axs[1],['E1','E2'],['(c) Transfer coverage','(d) Transfer error']):
 r=one(S11,source_table='X5_transfer_delta',endpoint=ep);err(ax,r,0,('delta_device','ci_low','ci_high'),idx=0,tag=ep+' transfer');ax.set_yticks([0],['E4→GW5']);ax.set_ylim(-.7,.7);zero(ax);grid(ax);ax.set_xlabel('ΔDevice '+('coverage (pp)' if ep=='E1' else 'P90 error (bpm)'));panel(ax,p);ax.margins(x=.2)
fig.legend(handles=legend_handles(('Frozen','Oracle')),loc='upper center',bbox_to_anchor=(.57,.93),ncol=2);fig.text(.5,.025,'Welch × Combined | Transfer uses E4-trained model',ha='center',fontsize=8)
save(fig,'F8_oracle_transfer_EXPLORATORY_POST_G3')

# Tables: source strings in CSV; formatted LaTeX cells linked to same raw source fields.
def tex(s):
 s=str(s);mp={'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}','−':'-','Δ':r'$\Delta$','×':r'$\times$','τ':r'$\tau$','±':r'$\pm$'};return ''.join(mp.get(c,c) for c in s)
def cell(r,c,outrow,outcol,dec=None):
 raw=r[c];val,display=rec(r,c,'table cell',dec=dec,output_row=outrow,output_col=outcol);return raw,display

def latex(name,caption,headers,rendered,align=None,wide=True,note='',font='\\footnotesize'):
 env='table*' if wide else 'table';align=align or 'l'*len(headers)
 s=[f'\\begin{{{env}}}[t]',r'\centering',r'\caption{'+tex(caption)+'}',r'\label{tab:'+name.lower()+'}',font,r'\setlength{\tabcolsep}{3pt}',r'\begin{tabular}{@{}'+align+'@{}}',r'\toprule',' & '.join(map(tex,headers))+r' \\',r'\midrule']
 for r in rendered:s.append(' & '.join(tex(a) for a in r)+r' \\')
 s.extend([r'\bottomrule',r'\end{tabular}'])
 if note:s.append(r'\par\vspace{2pt}{\footnotesize '+tex(note)+'}')
 s.append(f'\\end{{{env}}}');(O/'tables'/f'{name}.tex').write_text('\n'.join(s)+'\n',encoding='utf8')

def tab(name,rr,fields,headers=None,decimals=None,caption='',note='',fmt=None,align=None):
 use(name);out=[];rendered=[];decimals=decimals or {};headers=headers or fields
 for i,r in enumerate(rr,1):
  d={};ds=[]
  for f in fields:
   raw,dis=cell(r,f,i,f,decimals.get(f));d[f]=raw;ds.append(dis if fmt is None else fmt(f,dis))
  out.append(d);rendered.append(ds)
 write_csv(O/'tables'/f'{name}.csv',out,fields);latex(name,caption,headers,rendered,align=align,note=note)

def t1():
 use('T1');fields=['dataset','device','subjects','sessions','windows','ecg_valid_percent','device_absent_percent','steady_percent'];out=[];rendered=[]
 for i,r in enumerate(rows(T1),1):
  d={};ds=[]
  for f in fields:
   raw,dis=cell(r,f,i,f,2 if f.endswith('percent') else None);d[f]=raw;ds.append(dis.replace('NOT_REPORTED','NR'))
  out.append(d);rendered.append(ds)
 # WESAD total count is available but percentage fields are not supplied.
 w=one(WA,arm='WELCH',cohort='T_WESAD',delta_e4_s=0,sensitivity='MAIN');d={k:'NOT_REPORTED' for k in fields};d.update(dataset='WESAD',device='E4');d['subjects']=cell(w,'n_subjects',4,'subjects')[0];d['windows']=cell(w,'n_total',4,'windows')[0];out.append(d);rendered.append([d[k].replace('NOT_REPORTED','NR') for k in fields])
 write_csv(O/'tables/T1.csv',out,fields);latex('T1','Cohorts, wrist devices and windows',['Dataset','Arm','Subjects','Sessions','Windows','ECG valid (%)','Device signal absent (%)','Steady (%)'],rendered,align='llrrrrrr',note='S and T_E4: Empatica E4; T_GW5: Galaxy Watch 5. NR: not reported in the supplied cohort table. WESAD count is labels 1–4. GalaxyPPG device rows share the same participants and sessions.')
t1()

QS=['S','T_E4','T_GW5','delta_cohort','delta_device','delta_total']; SHORT={'S':'S','T_E4':'T_E4','T_GW5':'T_GW5','delta_cohort':'Cohort','delta_device':'Device','delta_total':'Total','S_NATIVE':'S native','S_BRIDGE':'S bridge','delta_cohort_bridge':'Cohort bridge','delta_cohort_native':'Cohort native','delta_total_bridge':'Total bridge','delta_total_native':'Total native'}
def endpoint_table(name,groups,caption,note):
 use(name);out=[];rendered=[];fields=['analysis_class','estimator','score','endpoint','quantity','value','ci_low','ci_high','unit'];ri=0
 for est,score,cls,pairs in groups:
  # Each pair has two endpoint rows; no reordering by outcome.
  for q,r1,r2 in pairs:
   displays=[]
   for ep,r in [('E1',r1),('E2',r2)]:
    ri+=1;d=dict(analysis_class=cls,estimator=est,score=score,endpoint=ep,quantity=r['quantity'],unit=r['unit']);z=[]
    for c in ['value','ci_low','ci_high']:
     raw,dis=cell(r,c,ri,c,2);d[c]=raw;z.append(dis)
    out.append(d);displays.append(z[0]+' ['+z[1]+', '+z[2]+']')
   rendered.append([est,score,{'CONFIRMATORY_G3':'C','EXPLORATORY_POST_G3':'X','PRESPECIFIED_SECONDARY':'PS','NOT_VERIFIED':'NV'}[cls],SHORT.get(q,q),*displays])
 write_csv(O/'tables'/f'{name}.csv',out,fields);latex(name,caption,['Estimator','Score','Class','Quantity','E1: levels (%), contrasts (pp), 95% CI','E2 (bpm), 95% CI'],rendered,align='llllll',note=note)
def group(est,score,cls,file,qs,selector):return est,score,cls,[(q,*[one(file,endpoint=ep,quantity=q,**selector) for ep in ['E1','E2']]) for q in qs]
# T2 primary exact frozen WELCH; CNN preplanned secondary, exact label not supplied.
assert all(r['analysis_class']==CO for r in rows('T05_HF2/numbers_ledger_HF2.csv') if r['source file']=='outputs/T05/tables/T2_primary_endpoints.csv')
assert all(r['analysis_class']==EX for r in rows(BEL))
endpoint_table('T2',[group('Welch','COMBINED',CO,FROZEN,QS,{}),group('CNN','COMBINED',PS,T3,QS,{'arm':'CNN','method':'COMBINED'}),group('BeliefPPG','COMBINED',EX,BEL,['S_BRIDGE','T_E4','T_GW5','delta_cohort_bridge','delta_device','delta_total_bridge'],{'score':'BELIEF_COMBINED'})],'Estimator robustness at grid zero','C = CONFIRMATORY_G3; PS = PRESPECIFIED_SECONDARY; X = EXPLORATORY_POST_G3. E1 levels are % (numeric pp convention in source); contrasts are pp. BeliefPPG uses bridge source. bridge: the DaLiA source passed through the same resampling path as GalaxyPPG (exploratory). 95% subject-bootstrap intervals.')
endpoint_table('S_belief_native_entropy',[group('BeliefPPG','COMBINED',EX,BEL,['S_NATIVE','T_E4','T_GW5','delta_cohort_native','delta_device','delta_total_native'],{'score':'BELIEF_COMBINED'}),group('BeliefPPG','ENTROPY',EX,BEL,['S_NATIVE','S_BRIDGE','T_E4','T_GW5','delta_cohort_native','delta_cohort_bridge','delta_device','delta_total_native','delta_total_bridge'],{'score':'BELIEF_ENTROPY'})],'BeliefPPG native and entropy at grid zero (exploratory)','X = EXPLORATORY_POST_G3. E1 levels in %, contrasts in pp; E2 in bpm. Both source variants retained for ENTROPY.')
# Full flags; compact readable headings and labels in LaTeX; preserve full machine strings in CSV.
shorts={'BELIEF_COMBINED':'COMBINED','BELIEF_ENTROPY':'ENTROPY','NOT_AVAILABLE':'NA','EXPLORATORY_POST_G3':'X','PREPROCESSING_DEPENDENT':'PREPROCESSING DEP.','MC_UNSTABLE':'MC UNSTABLE','NO_EVIDENCE':'NO EVIDENCE'}
def shrink(f,s):return shorts.get(s,SHORT.get(s,s))
f='X06_CB/decision_flags.csv';tab('S_decision_flags',rows(f),['analysis_class','score','endpoint','contrast','stage','EVIDENCE','PRACTICAL','FINAL_EVIDENCE','FINAL_PRACTICAL','sign','reason'],headers=['Class','Score','Ep.','Contrast','Stage','E','P','Final E','Final P','Sign','Reason'],caption='BeliefPPG decision flags (exploratory)',note='X = EXPLORATORY_POST_G3. E/P = evidence/practical; NA = not available. Full identifiers in CSV.',fmt=shrink)
f='X06_CB/mc_summary.csv';tab('S_mc_summary',rows(f),['analysis_class','score','endpoint','quantity','draws','finite_draws','minimum','maximum','sign_consistency','sign','unit'],headers=['Class','Score','Ep.','Quantity','Draws','Finite','Min.','Max.','Same sign','Sign','Unit'],decimals={'minimum':2,'maximum':2},caption='BeliefPPG Monte Carlo point ranges (exploratory)',note='X = EXPLORATORY_POST_G3. Primary and 20 MC draws. Units apply to min/max.',fmt=shrink)
# 81-grid range selection only, direct extrema rows (not a statistical re-estimate).
use('S_grid_ranges');out=[];rendered=[];ri=0
for est,score,cls,ff,sel,qs in [('Welch','COMBINED',CO,GRID,{'arm':'WELCH','method':'COMBINED'},QS),('CNN','COMBINED',PS,GRID,{'arm':'CNN','method':'COMBINED'},QS),('BeliefPPG','COMBINED',EX,BG,{'score':'BELIEF_COMBINED'},['S_NATIVE','S_BRIDGE','T_E4','T_GW5','delta_cohort_native','delta_cohort_bridge','delta_device','delta_total_native','delta_total_bridge']),('BeliefPPG','ENTROPY',EX,BG,{'score':'BELIEF_ENTROPY'},['S_NATIVE','S_BRIDGE','T_E4','T_GW5','delta_cohort_native','delta_cohort_bridge','delta_device','delta_total_native','delta_total_bridge'])]:
 for ep in ['E1','E2']:
  for q in qs:
   rr=rows(ff,endpoint=ep,quantity=q,**sel);assert len(rr)==81;valid=[r for r in rr if number(r['value']) is not None];ri+=1;d={'analysis_class':cls,'estimator':est,'score':score,'endpoint':ep,'quantity':q,'unit':rr[0]['unit'],'grid_points':81,'finite_points':len(valid)}
   vals=[]
   for field,fn in [('minimum',min),('maximum',max)]:
    if not valid:d[field]='NOT_AVAILABLE';vals.append('NA');continue
    r=fn(valid,key=lambda r:float(r['value']));raw,dis=cell(r,'value',ri,field,2);d[field]=raw;vals.append(dis)
   out.append(d);rendered.append([{'CONFIRMATORY_G3':'C','EXPLORATORY_POST_G3':'X','PRESPECIFIED_SECONDARY':'PS','NOT_VERIFIED':'NV'}[cls],est,score,ep,SHORT.get(q,q),*vals,d['unit'],str(len(valid))])
write_csv(O/'tables/S_grid_ranges.csv',out)
for j in range(2):
 latex('S_grid_ranges_part'+str(j+1),'Grid extrema (part '+str(j+1)+')',['Class','Estimator','Score','Ep.','Quantity','Min.','Max.','Unit','Finite'],rendered[30*j:30*(j+1)],note='C = CONFIRMATORY_G3; PS = PRESPECIFIED_SECONDARY; X = EXPLORATORY_POST_G3. Min/max are source-row selection, not recomputation.')
parts=[O/'tables'/f'S_grid_ranges_part{j}.tex' for j in (1,2)]
(O/'tables/S_grid_ranges.tex').write_text('\n'.join(p.read_text(encoding='utf8') for p in parts),encoding='utf8')
for p in parts:p.unlink()
# Supplement B1, full 24 rows, compact output.
tab('S_wesad_b1',rows(WBL),['analysis_class','score','endpoint','sensitivity','quantity','value','ci_low','ci_high','unit','n_windows','n_subjects'],headers=['Class','Score','Ep.','Mask','Quantity','Value','CI low','CI high','Unit','Windows','n'],decimals={'value':2,'ci_low':2,'ci_high':2},caption='Native BeliefPPG WESAD B1 (exploratory)',note='X = EXPLORATORY_POST_G3. MAIN and STEADY. No BeliefPPG B2 was computed.',fmt=shrink)
# Existing X04 B1/B2 data retain all timing shifts and sensitivity rows, in separate supplemental tables.
for name,f in [('S_x04_main',B1),('S_x04_sensitivity',BS)]:
 tab(name,rows(f),['analysis_class','arm','endpoint','contrast','delta_e4_s','sensitivity','point','ci_low','ci_high','unit','EVIDENCE','PRACTICAL'],headers=['Class','Arm','Ep.','Contrast','Shift (s)','Mask','Value','CI low','CI high','Unit','E','P'],decimals={'point':2,'ci_low':2,'ci_high':2},caption='X04 '+('main contrasts' if f==B1 else 'sensitivity contrasts')+' (exploratory)',note='X = EXPLORATORY_POST_G3. E/P = evidence/practical.',fmt=shrink)
# Write traces: every data access goes through rec(), including text cell formatting.
for name,rs in TRACE.items():
 if rs:write_csv(O/'figure_data'/f'{name}.csv',rs)
(O/'render_qa.json').write_text(json.dumps(qa,indent=2),encoding='utf8')
(O/'f3_scales.json').write_text(json.dumps(scales,indent=2),encoding='utf8')
print('TRACE_ROWS',sum(map(len,TRACE.values())),'FIGURES',len(qa),'TABLES',len(list((O/'tables').glob('*.csv'))),flush=True)

# Presentation labels for LaTeX only; machine CSV and trace remain unchanged.
def pretty_tex_tables():
 mapping={
  'S':'DaLiA (source)',r'T\_E4':'GalaxyPPG E4',r'T\_GW5':'GalaxyPPG GW5',
  'S native':'DaLiA (native)','S bridge':'DaLiA (bridge)',
  r'S\_STAT':'DaLiA (stationary)',r'T\_WESAD':'WESAD',
  'COMBINED':'Combined','ENTROPY':'Entropy','WELCH':'Welch',
  'ACC':'Accelerometer only',r'PPG\_SQI':'PPG quality index',
  r'MOSCATO\_ADAPT':'Adapted Moscato',
  'Cohort':r'$\Delta$Cohort','Device':r'$\Delta$Device','Total':r'$\Delta$Total',
  'Cohort bridge':r'$\Delta$Cohort (bridge)','Cohort native':r'$\Delta$Cohort (native)',
  'Total bridge':r'$\Delta$Total (bridge)','Total native':r'$\Delta$Total (native)',
  'C':r'\shortstack[l]{pre-specified\\primary}','PS':r'\shortstack[l]{pre-specified\\secondary}','X':'exploratory',
  'B1':r'\shortstack[l]{WESAD vs DaLiA,\\stationary}',
  'B2':r'\shortstack[l]{GalaxyPPG E4 vs\\WESAD, stationary}',
  'MAIN':'Stationary','STEADY':'Steady-state',r'NO\_POSSIBLE\_OVERLAP':r'\shortstack[l]{Exclude possible\\overlap}',
  'GRID':'Timing grid','MC':'Monte Carlo','FINAL':'Final','B1 MAIN':'WESAD vs DaLiA, stationary',
  'B1 STEADY':'same, steady-state','NONE':'None',
 }
 for file in (O/'tables').glob('*.tex'):
  lines=file.read_text(encoding='utf8').splitlines(); active=False; new=[]
  for line in lines:
   if line.startswith(r'\midrule'):active=True
   if line.startswith(r'\bottomrule'):active=False
   if active and line.endswith(r'\\'):
    cells=[x.strip() for x in line[:-2].split(' & ')]
    line=' & '.join(mapping.get(x,x) for x in cells)+r' \\'
   elif line.startswith(r'\par\vspace'):
    for old,newtext in [
     (r'C = CONFIRMATORY\_G3; PS = PRESPECIFIED\_SECONDARY; X = EXPLORATORY\_POST\_G3. ',''),
     (r'X = EXPLORATORY\_POST\_G3. ',''),
     (r'S and T\_E4: Empatica E4; T\_GW5: Galaxy Watch 5.','DaLiA and GalaxyPPG E4: Empatica E4; GW5: Galaxy Watch 5.'),
     ('MAIN and STEADY.','Stationary and steady-state.'),
     ('No BeliefPPG B2 was computed.','No BeliefPPG GalaxyPPG E4 vs WESAD contrast was computed.'),
     ('ENTROPY','Entropy')]:
      line=line.replace(old,newtext)
   new.append(line)
  file.write_text('\n'.join(new)+'\n',encoding='utf8')
pretty_tex_tables()

# Expand remaining descriptive decision-stage/reason codes without touching data.
for file in (O/'tables').glob('*.tex'):
 text=file.read_text(encoding='utf8')
 for old,new in {r'MAIN\_STEADY':'Stationary and steady-state','PREPROCESSING DEP.':'Preprocessing dependent','MC UNSTABLE':'Monte Carlo unstable','NO EVIDENCE':'No evidence'}.items():
  text=text.replace(' & '+old+' & ',' & '+new+' & ').replace(' & '+old+' '+r'\\',' & '+new+' '+r'\\')
 file.write_text(text,encoding='utf8')
