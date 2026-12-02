import csv,json,hashlib,math,pathlib,sys,shutil
from collections import Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':600})
X='EXPLORATORY_POST_G3'; C='CONFIRMATORY_G3'; colors={'S':'#0072B2','T_E4':'#D55E00','T_GW5':'#009E73'}


def _hf2_finite_number(value):
    import math
    try:
        return math.isfinite(float(value))
    except (ValueError, TypeError, OverflowError):
        return False

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def generate(root,dest,dry=False):
 root=pathlib.Path(root);dest=pathlib.Path(dest);dest.mkdir(parents=True,exist_ok=False)
 for d in ['tables','figures']:(dest/d).mkdir()
 ledger=[];cache={};hashes={}
 def read(rel):
  if rel not in cache:
   with (root/rel).open(encoding='utf-8-sig',newline='') as f:cache[rel]=[dict(r,_file=rel,_line=i) for i,r in enumerate(csv.DictReader(f),2)]
  return cache[rel]
 def x(name):return read('outputs/X01_HF1/'+name+'.csv')
 def t(name):return read('outputs/T05/tables/'+name+'.csv')
 def pick(rows,**kw):
  a=[r for r in rows if all(r.get(k)==v for k,v in kw.items())];assert len(a)==1,(kw,len(a));return a[0]
 def val(r,k,id,unit='',cls=X):
  v=float(r[k]);assert math.isfinite(v);ledger.append([id,r[k],unit,r['_file'],'line='+str(r['_line']),k,hashes.setdefault(r['_file'],sha(root/r['_file'])),cls]);return v
 def write(name,rows,cls=X):
  keys=list(dict.fromkeys(k for r in rows for k in r if not k.startswith('_')));keys=list(dict.fromkeys(keys+['analysis_class']))
  path=dest/'tables'/f'{name}.csv';out=[]
  for i,r in enumerate(rows):
   rr={k:r.get(k,'') for k in keys};rr['analysis_class']=r.get('analysis_class',cls);out.append(rr)
   for k in keys:
    try:v=float(rr[k]);assert math.isfinite(v)
    except (ValueError,TypeError,AssertionError):continue
    if '_file' in r:val(r,k,f'{name}:{i}:{k}',r.get('unit',''),rr['analysis_class'])
  with path.open('w',newline='',encoding='utf8') as f:w=csv.DictWriter(f,keys,lineterminator='\n');w.writeheader();w.writerows(out)
  (path.with_suffix('.md')).write_text('# '+name+'\n\n| '+' | '.join(keys)+' |\n| '+' | '.join(['---']*len(keys))+' |\n'+''.join('| '+' | '.join(str(r[k]).replace('|','\\|') for k in keys)+' |\n' for r in out),encoding='utf8')
 def meta(name,rows,cls=X,delta=(0,0),extra=None):
  data={'analysis_class':cls,'delta':delta,'CI method':'95% subject bootstrap, 2,000 draws','source files':sorted({r['_file'] for r in rows}),'n subjects':{},'n windows':{}}
  for r in rows:
   key='|'.join(str(r.get(k,'')) for k in ['dataset','device','arm','level','quantity','scenario','endpoint','sensitivity','_line'])
   for k in r:
    if k in ('subjects','source_subjects','galaxy_subjects') or k.startswith('n_') and 'subject' in k: data['n subjects'][key+'|'+k]=r[k]
    if k=='windows' or 'windows' in k and (k.startswith('n_') or k.startswith('paired_')):data['n windows'][key+'|'+k]=r[k]
  
  for j,r in enumerate(rows):
   for k in r:
    if k in ('subjects','source_subjects','galaxy_subjects','windows') or (k.startswith('n_') and ('subject' in k or 'windows' in k)) or k=='paired_ecg_valid_windows':
     try:val(r,k,f'{name}:meta:{j}:{k}','count',cls)
     except (ValueError,KeyError):pass
  data.update(extra or {});(dest/'figures'/f'{name}_caption_meta.json').write_text(json.dumps(data,indent=2,sort_keys=True)+'\n',encoding='utf8')
 def save(fig,name,rows):
  fig.suptitle(name.split('_',1)[0]+' | '+name.split('_',1)[1].replace('_'+X,'').replace('_',' ')+' | '+X);fig.savefig(dest/'figures'/f'{name}.pdf',bbox_inches='tight');fig.savefig(dest/'figures'/f'{name}.png',dpi=600,bbox_inches='tight');plt.close(fig);meta(name,rows)
 def point(ax,r,y,tag,cols=('value','ci_low','ci_high'),color='#0072B2',hollow=False,cls=X):
  try:v,lo,hi=[val(r,k,tag+':'+k,r.get('unit',''),cls) for k in cols]
  except (ValueError,KeyError):return
  ax.plot([lo,hi],[y,y],color=color,lw=1.4);ax.plot(v,y,'o',color=color,mfc='none' if hollow else color)
 s=t('S7_deviations_register');n=0
 for r in s:
  if r['type']=='OPS':n+=1;r['identifier']=f'OPS-{n:02}';r['reason']=r['reason'].removeprefix('[OPS]').strip()
 assert n==9
 additions=[('G0','TIMING_SUBSECOND_NOT_VERIFIED; T1 source clock plus ±4 s grid','T02_HF4'),('POLARITY','GW5 PPG polarity NOT_DOCUMENTED; no inversion applied','T04'),('C_GRID','C = 0.01 at grid edge; unchanged','T03'),('SQI','MOSCATO_ADAPT uses 13 SQIs; 14 was arithmetic erratum','T03B'),('CLOCK','UTC = phoneTimestamp − 32,400,000 ms','T02_HF2'),('X01_ERRATA','E1 activity mapping; E2 device-own error columns and identity gate; E3 metadata only; L2 pooled Galaxy composition and within-subject normalised standardisation weights for P90','X01'),('GW5_COUNT','Per-subject sum 27,950 vs pooled ALL 27,941','X01-HF1-QA-R1')]
 for id,reason,task in additions:
  evidence=f'reports/NCHU_5090_A01-{task}_DIRECTOR_DECISION.md';assert (root/evidence).is_file()
  if id=='G0':evidence+='; PROJECT_STATE.md timing_decision'
  if id=='X01_ERRATA':evidence+='; reports/NCHU_5090_A01-X01-HF1-QA-R2_DIRECTOR_DECISION.md'
  s.append(dict(type='DIRECTOR_DECISION',identifier=id,reason=reason,impact_class=X if id in ('X01_ERRATA','GW5_COUNT') else C,evidence_source=evidence,analysis_class=X if id in ('X01_ERRATA','GW5_COUNT') else C))
 write('S7_deviations_register',s,C)
 groups={'S8':['X1_levels','X1_81point_ranges','X1_cohort_contrasts','X1_exclusion_counts','X1_per_group_device'],'S9':['X2_discrimination','X2_calibration','X2_delta_device_paired','X2_auroc_ranges_81'],'S10':['X3_feature_shift_per_group','X3_score_ks_per_group'],'S11':['X5_tau','X5_results','X5_transfer_delta','X5_model_registry','X5_leakage_audit']}
 for name,files in groups.items():
  rows=[dict(r,source_table=f) for f in files for r in x(f)]
  if name=='S8':
   for r in rows:
    if r.get('n_subjects_lacking_group')=='1' and r.get('quantity')=='S' and r.get('sensitivity')=='MAIN':r['subject_lacking_group']='S6'
  write(name+'_'+X,rows)
  if name=='S11':
   registry=x('X5_model_registry');audit=x('X5_leakage_audit');assert len(registry)==69 and len(audit)==69 and all(r['heldout_in_inner_train']=='False' for r in audit)
   with (dest/'tables'/('S11_'+X+'.md')).open('a',encoding='utf8') as f:f.write('\nModel registry: 69 rows. Leakage audit: 69/69 records report no held-out subject in inner training. Source: X5_model_registry.csv; X5_leakage_audit.csv.\n')
 lev=x('X1_levels');con=x('X1_cohort_contrasts');ranges=x('X1_81point_ranges');fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
 for ax,ep in zip(axes,['E1','E2']):
  for arm,off in [('WELCH',-.12),('CNN',.12)]:
   for i,l in enumerate(['L0','L1','L2','L0−L2']):
    r=pick(lev,sensitivity='MAIN',arm=arm,level=l,endpoint=ep,quantity='delta_cohort') if i<3 else pick(con,sensitivity='MAIN',arm=arm,endpoint=ep,contrast='L0_minus_L2_delta_cohort')
    point(ax,r,i+off,f'F6:{ep}:{arm}:{l}',hollow=arm=='CNN')
   r=pick(ranges,sensitivity='MAIN',arm=arm,level='L2',endpoint=ep,quantity='delta_cohort');ax.plot([val(r,k,f'F6:{ep}:{arm}:range:{k}') for k in ['min_over_81','max_over_81']],[2+off+.06]*2,color='#777777',lw=.7)
  ax.set_yticks(range(4),['L0','L1','L2','L0−L2']);ax.set_xlabel(ep+(' (pp)' if ep=='E1' else ' (bpm)'));ax.axvline(0,color='gray',lw=.6)
 axes[0].plot([],[],'o',label='WELCH',color=colors['S']);axes[0].plot([],[],'o',mfc='none',label='CNN',color=colors['S']);axes[0].legend(frameon=False);save(fig,'F6_activity_'+X,lev+con+ranges)
 disc=x('X2_discrimination');cal=x('X2_calibration');rel=x('X2_reliability_10bins');delta=x('X2_delta_device_paired');fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
 for i,dev in enumerate(colors):
  for arm,off in [('WELCH',-.12),('CNN',.12)]:point(axes[0],pick(disc,dataset=dev,arm=arm),i+off,f'F7:{dev}:{arm}',('auroc','auroc_ci_low','auroc_ci_high'),colors[dev],arm=='CNN')
  rr=[r for r in rel if r['dataset']==dev and r['arm']=='WELCH'];r=pick(cal,dataset=dev,arm='WELCH');slope=val(r,'slope',f'F7:{dev}:slope');inter=val(r,'intercept',f'F7:{dev}:intercept');xx=[];yy=[]
  for j,r in enumerate(rr):
   try:a=val(r,'mean_predicted_error_probability',f'F7:{dev}:{j}:x');b=val(r,'observed_error_frequency',f'F7:{dev}:{j}:y')
   except ValueError:continue
   xx.append(a);yy.append(b)
  axes[1].plot(xx,yy,'o-',color=colors[dev],label=f'{dev}: slope {slope:.2f}, intercept {inter:.2f}')
 for arm,off in [('WELCH',-.12),('CNN',.12)]:point(axes[0],pick(delta,arm=arm),3+off,'F7:delta:'+arm,('delta_device_auroc','ci_low','ci_high'),hollow=arm=='CNN')
 axes[0].set_yticks(range(4),[*colors,'Paired Δ device']);axes[0].set_xlabel('AUROC / difference');axes[1].plot([0,1],[0,1],'--',color='gray');axes[1].set(xlabel='Predicted error probability',ylabel='Observed error frequency');axes[1].legend(frameon=False,fontsize=8);save(fig,'F7_discrimination_calibration_'+X,disc+cal+rel+delta)
 res=x('X5_results');tr=x('X5_transfer_delta');fig,axes=plt.subplots(1,4,figsize=(13,4),layout='constrained')
 for i,dev in enumerate(['T_E4','T_GW5']):
  r=pick(res,scenario='ORACLE',device=dev,endpoint='E2');point(axes[0],r,i+.12,'F8:'+dev+':oracleE2',color=colors[dev]);v=val(r,'frozen_value','F8:'+dev+':frozenE2','bpm');axes[0].plot(v,i-.12,'o',mfc='none',color=colors[dev]);fr=pick(lev,sensitivity='MAIN',arm='WELCH',level='L0',endpoint='E2',quantity=dev);assert abs(float(fr['value'])-v)<1e-9;point(axes[0],fr,i-.12,'F8:'+dev+':frozenCI',color=colors[dev],hollow=True)
  for off,cols,label in [(.12,('auroc','auroc_ci_low','auroc_ci_high'),'oracle'),(-.12,('frozen_auroc','frozen_auroc_ci_low','frozen_auroc_ci_high'),'frozen')]:point(axes[1],r,i+off,'F8:'+dev+':'+label,cols,colors[dev],off<0)
 for ax,label in zip(axes[:2],['E2 P90 (bpm)','AUROC']):ax.set_yticks([0,1],['T_E4','T_GW5']);ax.set_xlabel(label)
 for ax,ep in zip(axes[2:],['E1','E2']):point(ax,pick(tr,endpoint=ep),0,'F8:transfer:'+ep,('delta_device','ci_low','ci_high'));ax.set_yticks([]);ax.set_xlabel(ep+' Δ device');ax.set_title('δ = (0, 0) only');ax.axvline(0,color='gray',lw=.6)
 axes[0].plot([],[],'o',mfc='none',color='gray',label='Frozen');axes[0].plot([],[],'o',color='gray',label='Oracle');axes[0].legend(frameon=False);save(fig,'F8_oracle_transfer_'+X,res+tr)
 t1=t('T1_cohorts_windows');primary=t('T2_primary_endpoints');fig,axes=plt.subplots(1,2,figsize=(13.5,5.8),layout='constrained');qty=['S','T_E4','T_GW5','delta_cohort','delta_device','delta_total']
 for ax,ep,threshold in zip(axes,['E1','E2'],[10,2]):
  for i,q in enumerate(qty):point(ax,pick(primary,scope='ALL',endpoint=ep,quantity=q),i,'F2:'+ep+':'+q,color=colors.get(q,{'delta_cohort':'#0072B2','delta_device':'#D55E00','delta_total':'#009E73'}.get(q,'#0072B2')),cls=C)
  ax.set_yticks(range(6),['DaLiA E4 (S)','Galaxy E4','Galaxy GW5','Delta cohort','Delta device','Delta total']);ax.set_ylim(5.7,-.7);ax.axhline(2.5,color='#bbbbbb',lw=.6);ax.grid(axis='x',alpha=.15);ax.set_title(ep+' | 95% subject-bootstrap CI');ax.axvline(0,color='gray');ax.axvline(-threshold,ls='--',color='gray',label='practical threshold (±10 pp; ±2 bpm)');ax.axvline(threshold,ls='--',color='gray');ax.legend(frameon=False);ax.set_xlabel(ep+(' (pp)' if ep=='E1' else ' (bpm)'))
 fig.suptitle('F2 Primary decomposition | WELCH × COMBINED | δ = (0, 0)');fig.savefig(dest/'figures/F2_primary_decomposition.pdf');fig.savefig(dest/'figures/F2_primary_decomposition.png',dpi=600);plt.close(fig)
 for name in ['F2','F3','F4','F5']:
  extra={};rows=t1+primary
  if name in ('F3','F5'):extra['figure source files']=['outputs/T04_HF6/grid_81.csv']
  if name=='F2':extra['figure source files']=['outputs/T04_HF6/endpoints_primary.csv']
  if name=='F4':
   extra['GW5 unreported percent']=val(pick(t1,device='T_GW5'),'device_absent_percent','F4:unreported','%',C);extra['maximum reachable coverage fraction']={}
   for dev in colors:
    path='outputs/T03/risk_coverage_source.csv' if dev=='S' else 'outputs/T04/risk_coverage_galaxy.csv'
    if dry and not (root/path).exists():continue
    rr=[r for r in read(path) if r['method']=='COMBINED' and (r.get('scope')=='ALL' if dev=='S' else r.get('device')==dev and r.get('arm')=='WELCH')];rr_numeric=[r for r in rr if _hf2_finite_number(r.get('actual_coverage'))];assert rr_numeric, f'F4_NO_NUMERIC_COVERAGE:{dev}';r=max(rr_numeric,key=lambda r:float(r['actual_coverage']));extra['maximum reachable coverage fraction'][dev]=val(r,'actual_coverage','F4:max:'+dev,'fraction',C);rows+=rr
  meta(name,rows,C,delta='grid −4 to +4 s' if name=='F3' else (0,0),extra=extra)
 with (dest/'numbers_ledger_HF2.csv').open('w',newline='',encoding='utf8') as f:w=csv.writer(f,lineterminator='\n');w.writerow(['id','value','unit','source file','row key','column','source SHA-256','analysis_class']);w.writerows(ledger)
 for id,v,u,rel,key,col,h,cls in ledger:assert abs(float(v)-float(read(rel)[int(key[5:])-2][col]))<=1e-12 and sha(root/rel)==h,id
 print('LEDGER_PASS',len(ledger));return dest
