#!/usr/bin/env python3
"""T05 presentation-only production from immutable T03/T03B/T04/T04_HF6.
No estimation, bootstrap, models, or raw waveform handling. T1 describes
existing windows by counting already frozen rows, as explicitly requested.
"""
from __future__ import annotations
import argparse,collections,csv,hashlib,json,math,os,pathlib,re,sys
from dataclasses import dataclass

PID='NCHU_5090_A01';METHODS=('NONE','ACC','PPG_SQI','COMBINED','MOSCATO_ADAPT')
ARMS=('WELCH','CNN');DELTAS=('delta_cohort','delta_device','delta_total')
QTY=('S','T_E4','T_GW5','delta_cohort','delta_device','delta_total')
COLORS={'S':'#0072B2','T_E4':'#D55E00','T_GW5':'#009E73',
        'delta_cohort':'#0072B2','delta_device':'#D55E00','delta_total':'#009E73'}
BAD_STRINGS={'','NOT_AVAILABLE','NA','N/A','NONE','TRUE','FALSE','YES','NO'}


def required(ok,why):
    if not ok:raise RuntimeError(why)

def sha(path):
    h=hashlib.sha256()
    with pathlib.Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()

def num(x):
    try:
        if x is None or str(x).upper() in BAD_STRINGS:return None
        v=float(x)
        return v if math.isfinite(v) else None
    except (TypeError,ValueError):return None

def isnum(x):return num(x) is not None

def norm(x):return str(x) if x is not None else 'NOT_REPORTED'

class Frozen:
    def __init__(self,root):self.root=pathlib.Path(root);self.cache={};self.hashes={}
    def hash(self,rel):
        if rel not in self.hashes:self.hashes[rel]=sha(self.root/rel)
        return self.hashes[rel]
    def rows(self,rel):
        if rel not in self.cache:
            with (self.root/rel).open('r',newline='',encoding='utf-8-sig') as f:
                r=csv.DictReader(f);out=[]
                for lineno,row in enumerate(r,2):
                    row['_src']=rel;row['_line']='line='+str(lineno);out.append(row)
            self.cache[rel]=out
        return self.cache[rel]
    def row(self,rel,**filters):
        matches=[r for r in self.rows(rel) if all(str(r.get(k))==str(v) for k,v in filters.items())]
        required(len(matches)==1,'T05_SOURCE_ROW_NOT_UNIQUE:'+rel+':'+str(filters)+':'+str(len(matches)))
        return matches[0]

class Ledger:
    HEAD=['id','value','unit','source file','row key','column','source SHA-256']
    def __init__(self,frozen):self.fr=frozen;self.rows=[];self.ids=set();self.checks=[]
    def add(self,identifier,val,unit,row,column=None,source=None,rowkey=None,verified=True):
        if not isnum(val):return
        required(identifier not in self.ids,'T05_LEDGER_DUPLICATE_ID:'+identifier)
        self.ids.add(identifier)
        rel=source or row['_src'];key=rowkey or row['_line'];col=column or ''
        self.rows.append({'id':identifier,'value':str(val),'unit':unit,'source file':rel,
                          'row key':key,'column':col,'source SHA-256':self.fr.hash(rel)})
        # For numeric field from source, confirm without floating conversion,
        # or to 1e-12 for fractional presentation-only transforms.
        if verified and row is not None and str(key).startswith('line=') and col:
            v=num(row[col]);required(v is not None and abs(float(val)-v)<=1e-12,
                           'T05_LEDGER_SOURCE_VALUE_MISMATCH:'+identifier)
        return val
    def save(self,path):
        with pathlib.Path(path).open('w',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=self.HEAD,lineterminator='\n');w.writeheader();w.writerows(sorted(self.rows,key=lambda x:x['id']))
        print('T05_NUMBERS_LEDGER_PASS rows='+str(len(self.rows)),flush=True)

class Publisher:
    def __init__(self,root,dest):
        self.root=pathlib.Path(root);self.dest=pathlib.Path(dest);self.fr=Frozen(root);self.ledger=Ledger(self.fr)
        self.tables=self.dest/'tables';self.figures=self.dest/'figures'
        self.tables.mkdir(parents=True,exist_ok=True);self.figures.mkdir(parents=True,exist_ok=True)
        self.generated=[];self.table_counts={};self._matplotlib=None
    def table(self,name,heads,rows,caption,unit_map=None):
        unit_map=unit_map or {}
        # rows must have '_origin' dict for all observed numerical fields.
        output=self.tables/(name+'.csv')
        with output.open('w',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=heads,lineterminator='\n');w.writeheader()
            for i,r in enumerate(rows,1):
                w.writerow({c:norm(r.get(c,'')) for c in heads})
                origins=r.get('_origins',{})
                for c in heads:
                    v=r.get(c,'')
                    if isnum(v):
                        required(c in origins,'T05_TABLE_NUMERIC_WITHOUT_SOURCE:'+name+':'+str(i)+':'+c)
                        p=origins[c]
                        self.ledger.add(f'tables/{name}.csv:r{i:05d}:{c}',v,unit_map.get(c,''),p['row'],
                                        column=p['column'],source=p.get('source'),rowkey=p.get('rowkey'),
                                        verified=p.get('verified',True))
        self.generated.append(output)
        self.table_counts[name]=len(rows)
        # Markdown is a direct rendering of the CSV (no hand-entry or rounding).
        md=self.tables/(name+'.md')
        def esc(v):return str(v).replace('|','\\|').replace('\n',' ')
        with md.open('w',encoding='utf8',newline='\n') as f:
            f.write('# '+name.replace('_',' ')+'\n\n'+caption+'\n\n')
            f.write('| '+' | '.join(heads)+' |\n'+'| '+' | '.join(['---']*len(heads))+' |\n')
            for r in rows:f.write('| '+' | '.join(esc(norm(r.get(c,''))) for c in heads)+' |\n')
        self.generated.append(md)
        print('T05_TABLE_PASS '+name+' rows='+str(len(rows)),flush=True)
    def mirror(self,name,original,filter_fn=lambda x:True,caption='Presentation copy of frozen rows.'):
        source=self.fr.rows(original)
        selected=[r for r in source if filter_fn(r)]
        required(bool(selected),'T05_EMPTY_TABLE:'+name)
        cols=[c for c in selected[0] if not c.startswith('_')]
        rows=[]
        for r in selected:
            rows.append({**{c:r[c] for c in cols},'_origins':{c:{'row':r,'column':c} for c in cols if isnum(r[c])}})
        self.table(name,cols,rows,caption,{c:('bpm' if 'bpm' in c else 'fraction' if 'fraction' in c or 'coverage' in c else '') for c in cols})
    def regfig(self,id,v,unit,row,col):
        self.ledger.add('figures/'+id,str(v),unit,row,col)
    def plan_value(self,id,v,unit,key):
        rel='plan/02_Ke_hoach_v3_reframe_A.md'
        dummy={'_src':rel,'_line':'plan:'+key}
        self.ledger.add('figures/'+id,str(v),unit,dummy,column=key,verified=False)
    def plot_scale(self,id,raw,unit,row,col,factor):
        v=float(raw)*factor
        self.ledger.add('figures/'+id,repr(v),unit,row,column=col,
                        rowkey='scale:'+repr(float(factor))+':'+row['_line'],verified=False)
    def grid_dimension(self,id,number,row,col):
        self.ledger.add('figures/'+id,str(number),'grid cells per axis',row,column=col,
                        rowkey='grid:unique:'+col,verified=False)
    def plotlib(self):
        if self._matplotlib is None:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,
                                 'axes.spines.right':False,'figure.dpi':160,'savefig.dpi':600})
            self._matplotlib=plt
        return self._matplotlib
    def savefig(self,fig,name):
        plt=self.plotlib()
        pdf=self.figures/(name+'.pdf');png=self.figures/(name+'.png')
        fig.savefig(pdf,bbox_inches='tight',pad_inches=0.15,metadata={'Creator':'T05 frozen-output plotting'})
        fig.savefig(png,dpi=600,bbox_inches='tight',pad_inches=0.15)
        plt.close(fig)
        self.generated.extend([pdf,png]);print('T05_FIGURE_PASS '+name+' pdf/png',flush=True)

# provenance helper for a derived row whose numeric cells are copied verbatim
# from exactly one frozen source row.
def from_row(row,columns=None):
    fields=columns or [c for c in row if not c.startswith('_')]
    return {**{c:row[c] for c in fields},'_origins':{c:{'row':row,'column':c} for c in fields if isnum(row[c])}}

def attach(dst,key,value,row,col,unit=None,verified=True,source=None,rowkey=None):
    dst[key]=value;dst.setdefault('_origins',{})[key]={'row':row,'column':col,'verified':verified}
    if source:dst['_origins'][key]['source']=source
    if rowkey:dst['_origins'][key]['rowkey']=rowkey
    return dst

def primary_tables(p):
    path='outputs/T04_HF6/grid_81.csv';f=p.fr
    grid=f.rows(path);zero=[r for r in grid if r['delta_e4_s']=='0' and r['delta_gw5_s']=='0']
    flag_src=f.rows('outputs/T04_HF6/secondary_decision_flags.csv')
    flag_index={(r['arm'],r['method'],r['endpoint'],r['quantity']):r for r in flag_src}
    # T2: ALL and STEADY, primary arm/score.
    rows=[]
    for scope in ('ALL','STEADY'):
        g=zero if scope=='ALL' else [r for r in f.rows('outputs/T04_HF6/secondary_steady_grid_81.csv')
                                          if r['delta_e4_s']=='0' and r['delta_gw5_s']=='0']
        for r in g:
            if r['arm']!='WELCH' or r['method']!='COMBINED':continue
            d=from_row(r,['scope','arm','method','endpoint','quantity','value','ci_low','ci_high','unit',
                          'paired_ecg_valid_windows','paired_subjects','source_subjects','galaxy_subjects'])
            flags=flag_index.get((r['arm'],r['method'],r['endpoint'],r['quantity']))
            if flags and scope=='ALL':
                d['ci_excludes_zero_all_81']=flags['ci_excludes_zero_all_81']
                d['practical_threshold_all_81']=flags['practical_threshold_all_81']
            elif scope=='STEADY' and r['quantity'] in DELTAS[:2]:
                ci,pr=flags_from_grid(f,scope,r['arm'],r['method'],r['endpoint'],r['quantity'])
                d['ci_excludes_zero_all_81']=ci;d['practical_threshold_all_81']=pr
            else:d['ci_excludes_zero_all_81']='NOT_APPLICABLE';d['practical_threshold_all_81']='NOT_APPLICABLE'
            rows.append(d)
    order={x:i for i,x in enumerate(QTY)}
    rows.sort(key=lambda d:(['ALL','STEADY'].index(d['scope']),d['endpoint'],order[d['quantity']]))
    p.table('T2_primary_endpoints',list(rows[0].keys() - {'_origins'}) if False else [
        'scope','arm','method','endpoint','quantity','value','ci_low','ci_high','unit','paired_ecg_valid_windows',
        'paired_subjects','source_subjects','galaxy_subjects','ci_excludes_zero_all_81','practical_threshold_all_81'],rows,
        'WELCH x COMBINED; delta_E4 = delta_GW5 = 0 s. ALL and STEADY. C5 flags refer to all 81 timing points.',
        {'value':'as reported','ci_low':'as reported','ci_high':'as reported'})
    # T3: 2 arms x 5 scores x both endpoints x six quantities (ALL only).
    out=[]
    for r in zero:
        d=from_row(r,['arm','method','endpoint','quantity','value','ci_low','ci_high','unit','paired_ecg_valid_windows',
                       'paired_subjects','source_subjects','galaxy_subjects'])
        flags=flag_index.get((r['arm'],r['method'],r['endpoint'],r['quantity']))
        d['ci_excludes_zero_all_81']=flags['ci_excludes_zero_all_81'] if flags else 'NOT_APPLICABLE'
        d['practical_threshold_all_81']=flags['practical_threshold_all_81'] if flags else 'NOT_APPLICABLE'
        out.append(d)
    out.sort(key=lambda d:(ARMS.index(d['arm']),METHODS.index(d['method']),d['endpoint'],order[d['quantity']]))
    p.table('T3_secondary_all_scores', ['arm','method','endpoint','quantity','value','ci_low','ci_high','unit',
        'paired_ecg_valid_windows','paired_subjects','source_subjects','galaxy_subjects','ci_excludes_zero_all_81',
        'practical_threshold_all_81'],out,'Secondary descriptive. ALL, zero timing shift, frozen HF6 grid.')


def flags_from_grid(f,scope,arm,method,endpoint,quantity):
    rel='outputs/T04_HF6/'+('grid_81.csv' if scope=='ALL' else 'secondary_steady_grid_81.csv')
    grid=[r for r in f.rows(rel) if r['arm']==arm and r['method']==method and r['endpoint']==endpoint and r['quantity']==quantity]
    required(len(grid)==81,'T05_C5_GRID_INCOMPLETE:'+str((scope,arm,method,endpoint,quantity)))
    vals=[num(r['value']) for r in grid];lo=[num(r['ci_low']) for r in grid];hi=[num(r['ci_high']) for r in grid]
    if any(v is None for v in vals+lo+hi):return 'NOT_AVAILABLE','NOT_AVAILABLE'
    ci='YES' if all((l>0 or h<0) for l,h in zip(lo,hi)) else 'NO'
    threshold=10. if endpoint=='E1' else 2.
    practical='YES' if all(abs(v)>=threshold for v in vals) else 'NO'
    if scope=='ALL' and quantity in DELTAS[:2]:
        frozen=f.row('outputs/T04_HF6/secondary_decision_flags.csv',arm=arm,method=method,endpoint=endpoint,quantity=quantity)
        required(ci==frozen['ci_excludes_zero_all_81'] and practical==frozen['practical_threshold_all_81'],
                 'T05_C5_DISAGREES_WITH_FROZEN_HF6:'+str((arm,method,endpoint,quantity)))
    return ci,practical


def t1_cohorts(p):
    # Simple deterministic descriptive tabulation of already frozen window rows;
    # no signal computation, no new exclusion, no bootstrap, no subset selection.
    fr=p.fr
    def scan(rel,device_col,device):
        subjects=set();sessions=set();cnt=valid=missing=steady=0
        with (p.root/rel).open('r',newline='',encoding='utf8') as handle:
            for r in csv.DictReader(handle):
                if device_col and r[device_col]!=device:continue
                cnt+=1;subjects.add(r['subject'])
                if 'session_index' in r:sessions.add((r['subject'],r['session_index']))
                valid+=r['ecg_valid'].upper() in ('YES','TRUE','1')
                if 'device_present' in r:missing+=r['device_present'].upper() not in ('YES','TRUE','1')
                else:missing+=r['ppg_missing'].upper() in ('YES','TRUE','1')
                steady+=r['steady'].upper() in ('YES','TRUE','1')
        required(cnt>0,'T05_T1_EMPTY_DATASET:'+rel)
        return {'subjects':len(subjects),'sessions':len(sessions) if sessions else 'NOT_REPORTED',
                'windows':cnt,'ecg_valid_percent':100*valid/cnt,'device_absent_percent':100*missing/cnt,
                'steady_percent':100*steady/cnt}
    groups=[('DaLiA','S','outputs/T03/windows_dalia.csv','', ''),
            ('GalaxyPPG','T_E4','outputs/T04/windows_galaxy.csv','device','e4'),
            ('GalaxyPPG','T_GW5','outputs/T04/windows_galaxy.csv','device','galaxy')]
    rows=[]
    for dataset,device,rel,col,value in groups:
        stats=scan(rel,col,value)
        if dataset=='DaLiA':stats['device_absent_percent']='NOT_REPORTED'
        # Re-derive and validate counts from the same frozen file on run_all.
        r={'dataset':dataset,'device':device}
        dummy={'_src':rel,'_line':'AGG:'+('ALL' if not col else f'{col}={value}')}
        for key,val in stats.items():attach(r,key,val,dummy,'aggregate:'+key,verified=False)
        rows.append(r)
    p.table('T1_cohorts_windows',['dataset','device','subjects','sessions','windows','ecg_valid_percent',
                              'device_absent_percent','steady_percent'],rows,
            'Descriptive counts of frozen per-window rows, with percentages using window count as denominator. '
            'DaLiA sessions are NOT_REPORTED because its frozen windows table has no session field.',
            {'ecg_valid_percent':'%','device_absent_percent':'%','steady_percent':'%'})
    return rows


def supplemental_tables(p):
    f=p.fr
    p.mirror('S1_steady_full_grid','outputs/T04_HF6/secondary_steady_grid_81.csv',caption='STEADY: complete frozen 81-point grid, all methods and arms.')
    p.mirror('S2_cnn_all_grid','outputs/T04_HF6/grid_81.csv',lambda r:r['arm']=='CNN',
             'Secondary CNN: full frozen ALL timing grid.')
    p.mirror('S3_spol','outputs/T04/secondary_polarity.csv',caption='Opposite-polarity GalaxyWatch sensitivity (S-POL), frozen T04.')
    p.mirror('S4_per_activity','outputs/T04/secondary_per_subject_activity.csv',
             lambda r:r['scope'].startswith('ACTIVITY_'),'Per-activity, frozen T04 descriptive rows.')
    p.mirror('S5_per_subject','outputs/T04/secondary_per_subject_activity.csv',
             lambda r:r['scope'].startswith('SUBJECT_'),'Per-subject, frozen T04 descriptive rows.')
    p.mirror('S3_filter_secondary','outputs/T04/secondary_filter_effect.csv',
             caption='Secondary filter contrast, frozen T04.')
    # T03 Welch source has no 'arm'. Assignment WELCH is the frozen integration
    # convention from HF4, not a new estimator.
    sources=[]
    for src,arm in [('outputs/T03/source_arm_summary.csv','WELCH'),
                    ('outputs/T03B/source_arm_summary_t03b.csv',None)]:
        for row in f.rows(src):
            fields=[k for k in row if not k.startswith('_')]
            d=from_row(row,fields);d['arm']=row['arm'] if arm is None else arm
            d['source_dataset_file']=src
            sources.append(d)
    fields=['source_dataset_file','arm','scope','method','ECG_valid_windows','coverage_at_tau','kept_windows',
            'rank_coverage','p90_bpm','p90_ci_low_bpm','p90_ci_high_bpm','mae_bpm','median_absolute_error_bpm','subjects']
    # Seven-row CNN reproduction gate recorded as one numeric source field.
    cnn_file='outputs/T03B/result_status.json'
    status=json.loads((p.root/cnn_file).read_text('utf8'))
    mae=status['details']['cnn_subject_mae_bpm']
    gate={'source_dataset_file':cnn_file,'arm':'CNN','scope':'REPRODUCTION_GATE','method':'CNN_OOF',
          'p90_bpm':'NOT_APPLICABLE','cnn_oof_subject_mae_bpm':repr(mae)}
    attach(gate,'cnn_oof_subject_mae_bpm',repr(mae),{'_src':cnn_file,'_line':'json:details.cnn_subject_mae_bpm'},
           'details.cnn_subject_mae_bpm',verified=False)
    for d in sources:d['cnn_oof_subject_mae_bpm']='NOT_APPLICABLE'
    fields.append('cnn_oof_subject_mae_bpm');sources.append(gate)
    p.table('S6_dalia_source_arms',fields,sources,
            'Frozen T03/T03B source-arm summaries and CNN OOF reproduction gate from result_status.json.')
    # S7: unchanged source evidence. No impact classification is inferred.
    dev='outputs/T03B/deviations.md';lines=(p.root/dev).read_text('utf8').splitlines();s7=[]
    for line in lines:
        if line.lstrip().startswith('- [OPS]'):
            s7.append({'type':'OPS','identifier':'[OPS]','reason':line.lstrip()[2:].strip(),
                       'impact_class':'OPS_REPORTED_EFFECT_NOT_QUANTIFIED','evidence_source':dev})
    hf_names=('T02-HF1','T02-HF2','T02-HF3','T02-HF4','T03-HF1','T03B-HF1',
              'T04-HF1','T04-HF2','T04-HF3','T04-HF4','T04-HF5','T04-HF6','T04-HF6-HF1')
    registry_rel='configs/T05_HF_HISTORY.json'
    registry_path=p.root/registry_rel
    registry=json.loads(registry_path.read_text('utf8')) if registry_path.is_file() else []
    registry_by_name={entry['identifier']:entry for entry in registry}
    records=list((p.root/'configs').glob('*PATCH_RECORD.json'))
    for task in hf_names:
        # Exact task-key lookup: T04-HF6 must never resolve to T04-HF6-HF1.
        # Substring matching depends on filesystem enumeration order and
        # incorrectly compares unrelated records from different hotfixes.
        record_filename=task.replace('-','_')+'_PATCH_RECORD.json'
        matches=[file for file in records if file.name.casefold()==record_filename.casefold()]
        required(len(matches)<=1,'T05_HF_PATCH_RECORD_AMBIGUOUS:'+task)
        if matches:
            identity=json.loads(matches[0].read_text('utf8')).get('task_id')
            required(identity=='NCHU_5090_A01-'+task,
                     'T05_HF_PATCH_RECORD_TASK_ID_MISMATCH:'+task)
        known=registry_by_name.get(task)
        if known:
            reason=known['reason'];impact=known['impact_class']
            evidence=known['source_archive']+'#'+known['source_member']+' SHA256='+known['source_archive_sha256']
            if matches:
                obj=json.loads(matches[0].read_text('utf8'))
                if obj.get('reason'):
                    required(obj['reason']==reason,'T05_HF_HISTORY_CONFLICT:'+task)
        elif matches:
            obj=json.loads(matches[0].read_text('utf8'));reason=str(obj.get('reason','NOT_REPORTED'))
            impact=str(obj.get('patch_class',obj.get('impact_class','NOT_REPORTED')))
            evidence='configs/'+matches[0].name
        else:
            reason='NOT_REPORTED_IN_FROZEN_PATCH_RECORD';impact='NOT_REPORTED';evidence='NOT_AVAILABLE'
        s7.append({'type':'HOTFIX','identifier':task,'reason':reason,'impact_class':impact,'evidence_source':evidence})
    s7.append({'type':'HASH_DEVIATION','identifier':'T04 HR/IBI byte-hash',
               'reason':'HR.csv/IBI.csv content never opened for hashing; only recorded manifest path and size checked',
               'impact_class':'CONTENT_SHA256_NOT_VERIFIED_BY_DESIGN',
               'evidence_source':'outputs/T04/FILE_OPEN_AUDIT.txt'})
    p.table('S7_deviations_register',['type','identifier','reason','impact_class','evidence_source'],s7,
            'Deviations and operational details transcribed from frozen records. Missing reasons explicitly NOT_REPORTED.')


def figure_f2(p):
    plt=p.plotlib();source='outputs/T04_HF6/endpoints_primary.csv';rows=p.fr.rows(source)
    fig,axes=plt.subplots(1,2,figsize=(13.5,5.8),layout='constrained')
    labels={'S':'DaLiA E4 (S)','T_E4':'Galaxy E4','T_GW5':'Galaxy GW5',
            'delta_cohort':'Delta cohort','delta_device':'Delta device','delta_total':'Delta total'}
    for ax,ep in zip(axes,('E1','E2')):
        unit='pp' if ep=='E1' else 'bpm';threshold=10 if ep=='E1' else 2
        p.plan_value('F2:practical_threshold:'+ep,threshold,unit,'practical:'+ep)
        y=[]
        for i,quant in enumerate(QTY):
            r=next(x for x in rows if x['endpoint']==ep and x['quantity']==quant)
            v=num(r['value']);lo=num(r['ci_low']);hi=num(r['ci_high'])
            required(None not in (v,lo,hi),'T05_F2_PRIMARY_CI_UNAVAILABLE:'+ep+':'+quant)
            ident=f'F2:{ep}:{quant}'
            for field in ('value','ci_low','ci_high'):p.regfig(ident+':'+field,r[field],unit,r,field)
            ax.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt='o',color=COLORS[quant],capsize=3,elinewidth=1.7,markersize=6)
            y.append(labels[quant])
        ax.axvline(0,color='#777777',linewidth=0.9)
        for x in (-threshold,threshold):ax.axvline(x,color='#999999',linestyle='--',linewidth=0.8)
        ax.axhline(2.5,color='#bbbbbb',lw=0.6)
        ax.set_yticks(range(len(QTY)),y);ax.set_ylim(5.7,-.7)
        ax.set_xlabel('Coverage and differences (pp)' if ep=='E1' else 'P90 absolute HR error and differences (bpm)')
        ax.set_title(ep+' | 95% subject-bootstrap CI')
        ax.grid(axis='x',alpha=.15)
    rr=rows[0]
    for k in ('source_subjects','galaxy_subjects','delta_e4_s','delta_gw5_s'):
        p.regfig('F2:metadata:'+k,rr[k],'count' if 'subjects' in k else 's',rr,k)
    fig.suptitle('F2  Primary decomposition | WELCH x COMBINED | delta=(0,0)\nDaLiA n=15; GalaxyPPG paired n=23',fontsize=12)
    p.savefig(fig,'F2_primary_decomposition')


def figure_f3(p):
    import numpy as np
    from matplotlib.colors import TwoSlopeNorm
    plt=p.plotlib();source='outputs/T04_HF6/grid_81.csv';g=p.fr.rows(source)
    fig,axes=plt.subplots(2,2,figsize=(11,10),layout='constrained')
    for j,ep in enumerate(('E1','E2')):
        mats={};mask={}
        for quant in ('delta_cohort','delta_device'):
            rr=[r for r in g if r['arm']=='WELCH' and r['method']=='COMBINED' and r['endpoint']==ep and r['quantity']==quant]
            required(len(rr)==81,'T05_F3_MISSING_GRID')
            mat=np.full((9,9),np.nan);sig=np.zeros((9,9),bool)
            for r in rr:
                x=int(r['delta_gw5_s'])+4;y=int(r['delta_e4_s'])+4
                v=num(r['value']);lo=num(r['ci_low']);hi=num(r['ci_high']);required(v is not None,'T05_F3_NAN')
                mat[y,x]=v;sig[y,x]=lo is not None and hi is not None and (lo>0 or hi<0)
                for field in ('delta_e4_s','delta_gw5_s','value','ci_low','ci_high'):
                    p.regfig('F3:'+ep+':'+quant+':'+str(y)+':'+str(x)+':'+field,
                             r[field], 's' if field.startswith('delta_') else ('pp' if ep=='E1' else 'bpm'),r,field)
            mats[quant]=mat;mask[quant]=sig
        absmax=max(np.max(np.abs(m)) for m in mats.values());absmax=max(absmax,1e-6)
        cm=plt.get_cmap('BrBG');norm=TwoSlopeNorm(vmin=-absmax,vcenter=0,vmax=absmax)
        for k,quant in enumerate(('delta_cohort','delta_device')):
            ax=axes[j,k];im=ax.imshow(mats[quant],origin='lower',cmap=cm,norm=norm,interpolation='nearest')
            ys,xs=np.where(mask[quant]);ax.scatter(xs,ys,s=12,facecolors='none',edgecolors='black',linewidths=.8)
            ax.set_xticks(range(9),range(-4,5));ax.set_yticks(range(9),range(-4,5))
            ax.set_xlabel('GalaxyWatch shift delta_GW5 (s)');ax.set_ylabel('E4 shift delta_E4 (s)')
            ax.set_title(ep+' | '+quant)
            ax.set_aspect('equal')
        fig.colorbar(im,ax=axes[j,:].tolist(),shrink=.75,label='Difference ('+('pp' if ep=='E1' else 'bpm')+')')
    meta=next(r for r in g if r['arm']=='WELCH' and r['method']=='COMBINED' and r['endpoint']=='E1' and r['quantity']=='S')
    for k in ('source_subjects','galaxy_subjects'):
        p.regfig('F3:metadata:'+k,meta[k],'count',meta,k)
    p.grid_dimension('F3:e4_axis_count',9,meta,'delta_e4_s')
    p.grid_dimension('F3:gw5_axis_count',9,meta,'delta_gw5_s')
    fig.suptitle('F3  Timing robustness | WELCH x COMBINED | 9 x 9\nBlack rings: 95% CI excludes 0. GalaxyPPG n=23; DaLiA n=15',fontsize=12)
    p.savefig(fig,'F3_timing_robustness')


def figure_f4(p):
    plt=p.plotlib();rs=p.fr.rows('outputs/T03/risk_coverage_source.csv');rg=p.fr.rows('outputs/T04/risk_coverage_galaxy.csv')
    fig,ax=plt.subplots(figsize=(9,5.2),layout='constrained')
    p.plan_value('F4:operating_point_coverage',80,'%', 'coverage_80')
    primary=p.fr.row('outputs/T04_HF6/endpoints_primary.csv',endpoint='E1',quantity='S')
    for key in ('source_subjects','galaxy_subjects'):
        p.regfig('F4:metadata:'+key,primary[key],'count',primary,key)
    for device,label,rr in [
        ('S','DaLiA E4 (n=15)',[r for r in rs if r['method']=='COMBINED' and r['scope']=='ALL']),
        ('T_E4','Galaxy E4 (n=23)',[r for r in rg if r['device']=='T_E4' and r['method']=='COMBINED' and r['arm']=='WELCH']),
        ('T_GW5','Galaxy GW5 (n=23)',[r for r in rg if r['device']=='T_GW5' and r['method']=='COMBINED' and r['arm']=='WELCH'])]:
        required(len(rr)==41,'T05_F4_COVERAGE_GRID_NOT_41:'+device)
        rr=sorted(rr,key=lambda x:float(x['target_coverage']))
        xx=[];yy=[]
        for r in rr:
            if num(r['actual_coverage']) is not None and num(r['p90_bpm']) is not None:
                xx.append(float(r['actual_coverage'])*100);yy.append(float(r['p90_bpm']))
                p.plot_scale('F4:'+device+':'+r['target_coverage']+':actual_coverage_percent',
                             r['actual_coverage'],'%',r,'actual_coverage',100)
                p.regfig('F4:'+device+':'+r['target_coverage']+':p90_bpm',r['p90_bpm'],'bpm',r,'p90_bpm')
                p.plot_scale('F4:'+device+':'+r['target_coverage']+':target_coverage_percent',
                             r['target_coverage'],'%',r,'target_coverage',100)
        ax.plot(xx,yy,label=label,linewidth=1.8,color=COLORS[device]);
        at=[r for r in rr if abs(float(r['target_coverage'])-0.8)<1e-8]
        required(len(at)==1,'T05_F4_80_POINT_MISSING')
        if num(at[0]['p90_bpm']) is not None:
            ax.scatter([float(at[0]['actual_coverage'])*100],[float(at[0]['p90_bpm'])],
                       color=COLORS[device],s=64,edgecolors='white',linewidth=1,zorder=5)
    ax.axvline(80,color='#888888',linestyle='--',linewidth=.9)
    ax.set_xlim(59,101);ax.set_xlabel('Actual retained coverage (%)');ax.set_ylabel('P90 absolute HR error (bpm)')
    ax.set_title('F4  Frozen risk-coverage curves | WELCH x COMBINED | ALL')
    ax.legend(frameon=False);ax.grid(alpha=.2)
    p.savefig(fig,'F4_risk_coverage')


def figure_f5(p):
    plt=p.plotlib();allrows=p.fr.rows('outputs/T04_HF6/grid_81.csv')
    fig,axes=plt.subplots(1,2,figsize=(14,10),layout='constrained')
    labels=[]
    for ax,ep in zip(axes,('E1','E2')):
        ypos=0
        for arm in ARMS:
            for meth in METHODS:
                for quant in ('delta_cohort','delta_device'):
                    r=next(x for x in allrows if x['delta_e4_s']=='0' and x['delta_gw5_s']=='0'
                           and x['arm']==arm and x['method']==meth and x['endpoint']==ep and x['quantity']==quant)
                    v=num(r['value']);lo=num(r['ci_low']);hi=num(r['ci_high'])
                    if v is not None and lo is not None and hi is not None:
                        ax.errorbar(v,ypos,xerr=[[v-lo],[hi-v]],fmt='o',color=COLORS[quant],markersize=4,capsize=2,linewidth=1)
                        for col in ('value','ci_low','ci_high'):
                            p.regfig('F5:'+ep+':'+arm+':'+meth+':'+quant+':'+col,
                                      r[col],'pp' if ep=='E1' else 'bpm',r,col)
                    else:ax.text(.98,ypos,'NA',transform=ax.get_yaxis_transform(),ha='right',va='center',fontsize=7)
                    if ep=='E1':labels.append(arm+' / '+meth+' / '+quant.replace('delta_',''))
                    ypos+=1
        ax.axvline(0,color='#777777',linewidth=.8);ax.grid(axis='x',alpha=.2)
        ax.set_ylim(ypos-.25,-.7);ax.set_title(ep+' (pp)' if ep=='E1' else ep+' (bpm)')
        ax.set_xlabel('Difference and 95% CI ('+('pp' if ep=='E1' else 'bpm')+')')
        ax.set_yticks(range(ypos),labels if ep=='E1' else ['']*ypos)
    meta=next(r for r in allrows if r['arm']=='WELCH' and r['method']=='COMBINED' and r['endpoint']=='E1' and r['quantity']=='S')
    for k in ('source_subjects','galaxy_subjects','delta_e4_s','delta_gw5_s'):
        p.regfig('F5:metadata:'+k,meta[k],'count' if 'subjects' in k else 's',meta,k)
    fig.suptitle('F5  Secondary, descriptive | ALL | delta=(0,0)\nDaLiA n=15; GalaxyPPG n=23',fontsize=12)
    p.savefig(fig,'F5_secondary_forest')


def do_generate(root,dest):
    p=Publisher(root,dest)
    primary_tables(p);t1_cohorts(p);supplemental_tables(p)
    figure_f2(p);figure_f3(p);figure_f4(p);figure_f5(p)
    p.ledger.save(p.dest/'numbers_ledger.csv');p.generated.append(p.dest/'numbers_ledger.csv')
    return p

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--root',required=True);a.add_argument('--dest',required=True)
    args=a.parse_args()
    do_generate(args.root,args.dest)
