import sys, pathlib as pl, hashlib, json, re, os, zipfile, tempfile, shutil
import numpy as np
import pandas as pd
P=pl.Path; CLASS='EXPLORATORY_POST_G3'; B=2000
ST={'baseline','adaptation','meditation-1','meditation-2','keyboard-typing','mobile-typing','screen-reading','standing','tsst-prep','tsst-speech','ssst-prep','ssst-sing',*(f'rest-{i}' for i in range(1,6))}
AUD=set()
def audit(event,args):
 if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
  p=P(os.fsdecode(args[0]));
  if p.name.lower() in ('hr.csv','ibi.csv'):raise PermissionError('PROHIBITED_FILE')
  if p.suffix.lower() in ('.csv','.json','.txt','.md','.pkl','.zip','.pt','.py'):AUD.add(str(p.resolve()))
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def manifest(p,base,n):
 m={}
 for l in p.read_text(encoding='utf-8-sig').splitlines():
  h,k=l.split(None,1);k=k.strip().lstrip('*').replace('\\','/');q=(base/k).resolve();assert q.is_relative_to(base.resolve()) and k not in m;assert sha(q)==h.lower();m[k]=h
 assert len(m)==n;return m
def read(p):return pd.read_csv(p,low_memory=False,float_precision='round_trip',na_values=['NOT_AVAILABLE'])
def yes(x):return np.isin(np.char.upper(np.asarray(x,dtype=str)),['YES','TRUE','1'])
def num(x):return pd.to_numeric(x,errors='raise').to_numpy(float)
def ids_sort(x):
 m=re.fullmatch(r'(.*?)(\d+)',str(x));assert m;return m[1],int(m[2])
def draws(ids,k):return np.random.default_rng(np.random.SeedSequence(20261125).spawn(3)[k]).integers(0,len(ids),(B,len(ids)))
def flags(rows,ep):
 ev=all(np.isfinite([r['point'],r['ci_low'],r['ci_high']]).all() and (r['ci_low']>0 or r['ci_high']<0) for r in rows)
 return ('YES' if ev else 'NO','YES' if ev and all(abs(r['point'])>=(10 if ep=='E1' else 2) for r in rows) else 'NO')
def frame(d,valid,hr,ref,score,idx):
 return pd.DataFrame(dict(subject=d.subject.astype(str),idx=idx,valid=valid,hr=hr,ref=ref,score=score))
def coverage(d,tau):
 v=d[d.valid];assert len(v);return float(100*(v.hr.notna()&v.score.notna()&(v.score>=tau)).groupby(v.subject).mean().mean())
def evaluate(d,tau,k,alg):
 s=d.subject.to_numpy(str);v=d.valid.to_numpy(bool);h=num(d.hr);r=num(d.ref);sc=num(d.score);missing=~np.isfinite(h);idx=d.idx.to_numpy();ids=sorted(set(s[v]),key=ids_sort);assert ids and np.isfinite(r[v]).all();mp={x:i for i,x in enumerate(ids)};dr=draws(ids,k);counts=np.array([np.bincount(row,minlength=len(ids)) for row in dr]);cv=np.array([100*np.sum(v&(s==x)&~missing&np.isfinite(sc)&(sc>=tau))/np.sum(v&(s==x)) for x in ids]);out={'E1':float(cv.mean()),'E1_draws':cv[dr].mean(1),'n_subjects':len(ids),'n_windows':int(v.sum()),'n_total':len(d),'n_missing':int((v&missing).sum())}
 try:sel,actual=alg.rank_keep(sc,s,idx,v,missing,.8)
 except RuntimeError as e:
  if str(e)!='RANK_COVERAGE_UNREACHABLE':raise
  out.update(E2=np.nan,E2_draws=np.full(B,np.nan),n_kept=0,rank_coverage=np.nan);return out
 err=np.abs(h-r);assert np.isfinite(err[sel]).all();out.update(E2=alg.weighted_quantile(err[sel],s[sel],.9),n_kept=int(sel.sum()),rank_coverage=actual)
 e=err[sel];ind=np.array([mp[x] for x in s[sel]]);o=np.argsort(e,kind='stable');e=e[o];ind=ind[o];den=np.bincount(ind,minlength=len(ids));prefix=np.array([np.cumsum(ind==j) for j in range(len(ids))]);w=np.divide(counts,den,out=np.zeros_like(counts,dtype=float),where=den>0);mass=(counts*(den>0)).sum(1);lo=np.zeros(B,int);hi=np.full(B,len(e)-1,int)
 while np.any(lo<hi):
  mid=(lo+hi)//2;ok=(w*prefix[:,mid].T).sum(1)>=.9*mass;hi=np.where(ok,mid,hi);lo=np.where(ok,lo,mid+1)
 out['E2_draws']=np.where(mass>0,e[lo],np.nan);return out
def contrast(a,b,ep,arm,name,delta,sens):
 z=b[ep+'_draws']-a[ep+'_draws'];ci=np.quantile(z,[.025,.975]) if np.isfinite(z).all() else [np.nan,np.nan]
 return dict(arm=arm,endpoint=ep,contrast=name,delta_e4_s=delta,sensitivity=sens,point=b[ep]-a[ep],ci_low=ci[0],ci_high=ci[1],n_subjects_left=a['n_subjects'],n_subjects_right=b['n_subjects'],n_windows_left=a['n_windows'],n_windows_right=b['n_windows'],unit='pp' if ep=='E1' else 'bpm',analysis_class=CLASS)
def main():
 sys.addaudithook(audit);root=P.cwd()/'NCHU_5090_A01';out=root/'outputs/X04';stage=root/'outputs/X04_STAGE';assert not out.exists();report=root/'reports/NCHU_5090_A01-X04_REPORT.md';bundle=root/'NCHU_5090_A01_X04_REVIEW_BUNDLE.zip';assert not report.exists() and not bundle.exists()
 m=manifest(stage/'SHA256SUMS.txt',stage,4);assert m=={'overlap_check.csv':'6168e5bb2cc191252ce37094062070d3b1785378bf4021182df3b54bde9ea9c9','windows_wesad_welch.csv':'5e31c098d8e28addec71b6238964cb2921ca0d130e558e1747f1a56b58b5c4e9','dalia_equivalence.csv':'78aa201735b7d09b45bf313a7cdce85ddb4484dcbbd23a7f3f0dda17f4375812','windows_wesad_cnn.csv':'0305e188f74200dfe45dd233844f5eff33fe9c9adcf190250634ce1b8511790f'}
 src=(root/'src/x04/run.py').read_text();prefix=src.split(" print('=== G2 LOCK SCHEMA ===')")[0];assert prefix!=src;ns={'__name__':'preflight'};exec(compile(prefix,'preflight','exec'),ns);ns['main']();sys.path.insert(0,str(root/'src/t03'));import algorithms as alg
 tau={'WELCH':.2284122303600185,'CNN':json.loads((root/'outputs/T03B/thresholds_t03b.json').read_text())['CNN']['COMBINED']['tau']};assert tau['CNN']==.4502288417296061
 g=read(root/'outputs/T04/windows_galaxy.csv');g=g[g.device.eq('e4')].copy();assert set(g.activity)<=ST|{'walking','running','jogging'};g=g[g.activity.isin(ST)].copy();sh=[json.loads(x) for x in g.ecg_shift_results_json]
 def galaxy(arm,d):
  v=np.array([x[str(d)][0] for x in sh],bool);r=np.array([x[str(d)][1] if x[str(d)][0] else np.nan for x in sh],float);return frame(g,v,num(g['HR_PPG_welch' if arm=='WELCH' else 'HR_CNN']),r,num(g['score_'+arm+'_COMBINED']),g.t_start_utc_ms)
 ref=read(root/'outputs/X01_HF1/X1_per_group_device.csv');q=ref[(ref.sensitivity=='MAIN')&(ref.arm=='WELCH')&(ref.group=='STATIONARY')&(ref.device=='T_E4')&(ref.endpoint=='E1')];actual=coverage(galaxy('WELCH',0),tau['WELCH']);expected=68.3014041699453
 if len(q)!=1 or abs(float(q.value.iloc[0])-expected)>1e-9 or abs(actual-expected)>1e-9:print('CROSSCHECK_FAIL',actual);return 31
 print('CROSSCHECK_PASS',actual,flush=True)
 s=read(root/'outputs/T03/windows_dalia.csv');c=read(root/'outputs/T03B/cnn_oof.csv');keys=['subject','window_i'];assert s[keys].equals(c[keys]);valid=yes(s.ecg_valid);assert np.array_equal(valid,yes(c.ecg_valid));scores=np.full(len(s),np.nan)
 for sid in sorted(s.subject.unique(),key=ids_sort):
  cp=root/'outputs/T03B/checkpoints/cnn_combined'/f'{sid}.json';mm=json.loads(cp.with_name(cp.name+'.manifest.json').read_text());assert mm['sha256']==sha(cp);j=json.loads(cp.read_text());mask=s.subject.eq(sid).to_numpy()&valid;assert j['fold']['held_out']==sid and len(j['score'])==mask.sum();scores[mask]=j['score']
 mapping=read(root/'outputs/X01_HF1/X1_activity_code_mapping.csv');codes=mapping[mapping.activity_name.isin(['sitting','driving','working'])].activity_code;assert set(codes)=={1,5,8};stat=s.activity.isin(codes).to_numpy();w=read(stage/'windows_wesad_welch.csv');wc=read(stage/'windows_wesad_cnn.csv');assert len(w)==len(wc)==22178 and not w.duplicated(keys).any() and not wc.duplicated(keys).any();w=w.merge(wc,on=keys,validate='one_to_one');assert len(w)==22178 and set(w.label)<={1,2,3,4};eq=read(stage/'dalia_equivalence.csv');assert len(eq)==8702 and eq.status.eq('PASS').all();over=read(stage/'overlap_check.csv');assert len(over)==225 and not over.astype(str).eq('POSSIBLE_OVERLAP').any().any();assert (pd.Series(yes(w.ecg_valid)).groupby(w.subject).mean()>=.5).sum()>=12
 rows=[];sens=[];ident=[];avail=[]
 for arm in tau:
  sf=frame(s,valid,num(s.HR_PPG if arm=='WELCH' else c.HR_CNN_bpm),num(s.HR_ECG),num(s.score_COMBINED) if arm=='WELCH' else scores,s.window_i);wf=frame(w,yes(w.ecg_valid),num(w.HR_PPG if arm=='WELCH' else w.HR_CNN),num(w.HR_ECG),num(w.score_COMBINED if arm=='WELCH' else w.score_CNN_COMBINED),w.window_i)
  def ev(d,k,name,delta=0,sensitivity='MAIN'):
   z=evaluate(d,tau[arm],k,alg);avail.append(dict(arm=arm,cohort=name,delta_e4_s=delta,sensitivity=sensitivity,**{x:y for x,y in z.items() if not x.endswith('_draws')},analysis_class=CLASS));return z
  a=ev(sf[stat],0,'S_STAT');b=ev(wf,1,'T_WESAD');aa=ev(sf[stat&yes(s.steady)],0,'S_STAT',sensitivity='STEADY');bb=ev(wf[yes(w.steady)],1,'T_WESAD',sensitivity='STEADY');gg={d:ev(galaxy(arm,d),2,'T_E4_STAT',d) for d in range(-4,5)}
  for ep in ('E1','E2'):
   r1=contrast(a,b,ep,arm,'B1',0,'MAIN');r2=contrast(aa,bb,ep,arm,'B1',0,'STEADY');r3=contrast(a,b,ep,arm,'B1',0,'NO_POSSIBLE_OVERLAP');r3['note']='identical to main';f=flags([r1,r2],ep)
   for r in (r1,r2,r3):r.update(EVIDENCE=f[0],PRACTICAL=f[1])
   rows.append(r1);sens.extend([r2,r3]);grid=[contrast(b,gg[d],ep,arm,'B2',d,'MAIN') for d in gg];f=flags(grid,ep)
   for r in grid:
    r.update(EVIDENCE=f[0],PRACTICAL=f[1]);d=r['delta_e4_s'];direct=gg[d][ep]-a[ep];res=r1['point']+r['point']-direct;assert not np.isfinite(direct) or abs(res)<=1e-9;ident.append(dict(arm=arm,endpoint=ep,delta_e4_s=d,B1=r1['point'],B2=r['point'],direct=direct,residual=res,status='PASS' if np.isfinite(res) else 'NOT_AVAILABLE',analysis_class=CLASS));rows.append(r)
  print('ARM_COMPLETE',arm,flush=True)
 tables={'B_contrasts.csv':rows,'B_sensitivity.csv':sens,'identity_check.csv':ident,'availability_summary.csv':avail,'numbers_ledger_X04.csv':[dict(r,source_table=t) for t,rr in [('B_contrasts.csv',rows),('B_sensitivity.csv',sens)] for r in rr]}
 assert manifest(stage/'SHA256SUMS.txt',stage,4)==m
 tmp=P(tempfile.mkdtemp(prefix='.x04_c_',dir=out.parent));
 for name,rr in tables.items():pd.DataFrame(rr).to_csv(tmp/name,index=False,na_rep='NOT_AVAILABLE',lineterminator='\n',float_format='%.17g')
 (tmp/'FILE_OPEN_AUDIT.txt').write_text('PROHIBITED_OPEN_GUARD=ACTIVE\n'+ '\n'.join(sorted(AUD))+'\n',encoding='utf8');(tmp/'SHA256SUMS.txt').write_bytes(''.join(f'{sha(p)}  {p.name}\n' for p in sorted(tmp.iterdir())).encode());manifest(tmp/'SHA256SUMS.txt',tmp,6)
 text='# X04 report\n\nAnalysis class: EXPLORATORY_POST_G3. WELCH primary; CNN secondary.\n\nCross-check: '+str(actual)+' pp. DaLiA equivalence: 8702 PASS, 0 FAIL. WESAD keys: 22178. Possible overlap: 0 flagged; sensitivity identical to main.\n\nBootstrap: 2000 subject draws, seed 20261125, streams 0/1/2; fixed original rank selection, conditional selected-error CDF as frozen T04.\n\nHR_CNN equivalence not testable without Galaxy reprocessing; CNN is secondary.\n\nAggregate results are in B_contrasts.csv and B_sensitivity.csv.\n\nDIRECTOR HANDOFF (PROJECT=NCHU_5090_A01, TASK=X04)\n'
 assert not out.exists();tmp.rename(out);report.write_text(text,encoding='utf8');
 with zipfile.ZipFile(bundle,'x',zipfile.ZIP_DEFLATED) as z:
  for name in tables:z.write(out/name,name)
  z.write(report,report.name);z.writestr('SHA256SUMS.txt',''.join(f'{sha(out/name)}  {name}\n' for name in tables)+f'{sha(report)}  {report.name}\n')
 with zipfile.ZipFile(bundle) as z:assert z.testzip() is None and len(z.namelist())==7
 print('X04_COMPLETE',len(rows),len(sens),len(ident),'BUNDLE_SHA256',sha(bundle));return 0
if __name__=='__main__':sys.exit(main())
