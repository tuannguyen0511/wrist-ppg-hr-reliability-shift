#!/usr/bin/env python3
"""Cross-check all T05 CSV numeric cells and plotted values against ledger.
Row-by-row SHA and source dereferencing; no new statistical inference.
"""
from __future__ import annotations
import csv,hashlib,json,math,pathlib
from generate import Frozen,Ledger,isnum,num,required

def verify_ledger(root,out):
    fr=Frozen(root);out=pathlib.Path(out)
    with (out/'numbers_ledger.csv').open('r',newline='',encoding='utf8') as f:entries=list(csv.DictReader(f))
    lookup={r['id']:r for r in entries}
    required(len(lookup)==len(entries),'T05_DUPLICATE_LEDGER_KEYS')
    # Every numeric CSV cell must have precisely one registered ledger key.
    seen=set()
    for path in sorted((out/'tables').glob('*.csv')):
        with path.open('r',newline='',encoding='utf8') as f:
            for i,row in enumerate(csv.DictReader(f),1):
                for col,value in row.items():
                    if isnum(value):
                        key=f'tables/{path.name}:r{i:05d}:{col}'
                        required(key in lookup,'T05_MISSING_TABLE_LEDGER:'+key)
                        required(abs(float(value)-float(lookup[key]['value']))<=1e-12,
                                 'T05_TABLE_LEDGER_VALUE_MISMATCH:'+key)
                        seen.add(key)
    aggregate_cache={}
    checked=0
    for r in entries:
        ref=r['source file'];k=r['row key'];column=r['column'];expected=float(r['value'])
        required(fr.hash(ref)==r['source SHA-256'],'T05_LEDGER_SHA256_MISMATCH:'+ref)
        if k.startswith('line='):
            index=int(k[5:])-2
            rows=fr.rows(ref)
            required(0<=index<len(rows),'T05_LEDGER_SOURCE_ROW_OUT_OF_BOUNDS:'+k)
            actual=num(rows[index].get(column))
            required(actual is not None,'T05_LEDGER_MISSING_SOURCE_CELL:'+column)
            required(abs(actual-expected)<=1e-12,'T05_LEDGER_NUMERIC_MISMATCH:'+r['id'])
        elif k.startswith('json:'):
            obj=json.loads((pathlib.Path(root)/ref).read_text('utf8'))
            for part in column.split('.'):obj=obj[part]
            required(abs(float(obj)-expected)<=1e-12,'T05_LEDGER_JSON_MISMATCH:'+r['id'])
        elif k.startswith('plan:'):
            text=(pathlib.Path(root)/ref).read_text('utf8')
            item=k[len('plan:'):]
            if item=='practical:E1':
                pattern=r'E1:\s*\|Δ\|\s*≥\s*(\d+)\s*pp'
            elif item=='practical:E2':
                pattern=r'E2:\s*\|Δ\|\s*≥\s*(\d+)\s*bpm'
            elif item=='coverage_80':
                pattern=r'giữ\s*(\d+)\s*%\s*cửa\s*sổ'
            else:raise RuntimeError('T05_UNRECOGNISED_PLAN_VALUE:'+item)
            import re
            m=re.search(pattern,text,re.I)
            required(m is not None and abs(float(m.group(1))-expected)<=1e-12,
                     'T05_PLOT_PLAN_VALUE_NOT_LOCKED:'+r['id'])
        elif k.startswith('scale:'):
            _,factor,line=k.split(':',2)
            index=int(line.split('=')[1])-2
            values=fr.rows(ref);v=num(values[index].get(column))
            required(v is not None and abs(v*float(factor)-expected)<=1e-12,
                     'T05_PLOT_SCALING_NOT_FROM_FROZEN_SOURCE:'+r['id'])
        elif k.startswith('grid:unique:'):
            col=k[len('grid:unique:'):]
            values=fr.rows(ref)
            # Count only original frozen WELCH x COMBINED E1 S grid cells.
            selection={row[col] for row in values if row.get('arm')=='WELCH'
                       and row.get('method')=='COMBINED' and row.get('endpoint')=='E1'
                       and row.get('quantity')=='S'}
            required(abs(len(selection)-expected)<=1e-12,'T05_GRID_AXIS_DIMENSION_MISMATCH')
        elif k.startswith('AGG:'):
            cache_key=(ref,k)
            if cache_key not in aggregate_cache:
                token=k[4:];column_name,value=(token.split('=',1) if '=' in token else ('', ''))
                subjects=set();sessions=set();total=valid=missing=steady=0
                with (pathlib.Path(root)/ref).open('r',newline='',encoding='utf8') as f:
                    for data in csv.DictReader(f):
                        if column_name and data[column_name]!=value:continue
                        total+=1;subjects.add(data['subject'])
                        if 'session_index' in data:sessions.add((data['subject'],data['session_index']))
                        valid+=data['ecg_valid'].upper() in ('YES','TRUE','1')
                        steady+=data['steady'].upper() in ('YES','TRUE','1')
                        if 'device_present' in data:missing+=data['device_present'].upper() not in ('YES','TRUE','1')
                        else:missing+=data['ppg_missing'].upper() in ('YES','TRUE','1')
                required(total>0,'T05_LEDGER_EMPTY_AGG:'+k)
                aggregate_cache[cache_key]={'aggregate:subjects':len(subjects),
                    'aggregate:sessions':len(sessions),'aggregate:windows':total,
                    'aggregate:ecg_valid_percent':100*valid/total,
                    'aggregate:device_absent_percent':100*missing/total,
                    'aggregate:steady_percent':100*steady/total}
            actual=aggregate_cache[cache_key].get(column)
            required(actual is not None and abs(float(actual)-expected)<=1e-12,
                     'T05_LEDGER_AGG_VALUE_MISMATCH:'+r['id'])
        else:raise RuntimeError('T05_UNSUPPORTED_LEDGER_ROW_KEY:'+k)
        checked+=1
    table_keys={k for k in lookup if k.startswith('tables/')}
    required(table_keys==seen,'T05_LEDGER_UNUSED_TABLE_KEYS count='+str(len(table_keys^seen)))
    figure_keys={k for k in lookup if k.startswith('figures/')}
    required(len(figure_keys)>0 and not (set(lookup)-table_keys-figure_keys), 'T05_LEDGER_FIGURE_KEYS_INVALID')
    print(f'T05_LEDGER_SOURCE_RECHECK_PASS cells={checked} tables={len(table_keys)} figure_data={len(figure_keys)} tol=1e-12',flush=True)
    return {'ledger_entries':checked,'table_entries':len(table_keys),'figure_entries':len(figure_keys)}

if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('--root',required=True);a.add_argument('--out',required=True)
    o=a.parse_args();verify_ledger(o.root,o.out)
