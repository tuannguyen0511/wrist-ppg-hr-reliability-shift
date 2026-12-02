#!/usr/bin/env python3
"""Read-only source, trace, CSV, LaTeX and exported SVG label verification."""
import argparse,csv,json,math,re,collections
from pathlib import Path
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,default=Path(__file__).resolve().parent);a=p.parse_args();I=a.input.resolve();O=a.output.resolve()
def read(p):
 with p.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def num(x):
 try:
  v=float(x);return v if math.isfinite(v) else None
 except (ValueError,TypeError):return None
def eq(a,b):assert abs(float(a)-float(b))<=1e-9,(a,b)
cache={};total=0;tc=0;labels=0;direct=0
for tf in sorted((O/'figure_data').glob('*.csv')):
 rr=read(tf);table=O/'tables'/tf.name;tr=read(table) if table.exists() else []; mapping={};
 for t in rr:
  f=t['source_file'];assert f.startswith('data/') and '..' not in Path(f).parts
  if f not in cache:cache[f]=read(I/f)
  r=cache[f][int(t['csv_record'])-2];assert all(r[k]==v for k,v in json.loads(t['row_key']).items());raw=r[t['column']];assert raw==t['source_value'];v=num(raw);factor=float(t['factor'])
  if v is not None:
   v*=factor;eq(t['value'],v);disp=f'{v:.{int(t["decimals"])}f}' if t['decimals'] else (raw if factor==1 else str(v));assert disp==t['display'],t
  else:assert t['value']==raw and t['display']==raw,t
  if t['output_row']:
   key=(int(t['output_row']),t['output_column']);assert key not in mapping;mapping[key]=t['display'];out=tr[key[0]-1][key[1]]
   if v is not None:eq(out,v)
   else:assert out==raw
   direct+=1
  total+=1
 if tr:
  tex=(O/'tables'/tf.with_suffix('.tex').name).read_text(encoding='utf8');rendered=[];active=False
  for line in tex.splitlines():
   if line.startswith('\\midrule'):active=True;continue
   if line.startswith('\\bottomrule'):active=False;continue
   if active and line.endswith('\\\\'):rendered.append([x.strip() for x in line[:-2].split(' & ')])
  if tf.stem in ('T2','S_belief_native_entropy'):
   assert len(rendered)*2==len(tr)
   for i,r in enumerate(tr,1):
    z=[mapping[i,k] for k in ('value','ci_low','ci_high')];assert rendered[(i-1)//2][4+(i-1)%2]==f'{z[0]} [{z[1]}, {z[2]}]';tc+=3
  elif tf.stem=='S_grid_ranges':
   assert len(rendered)==len(tr)
   for i,r in enumerate(tr,1):
    f='data/X06_CB/grid_81.csv' if r['estimator']=='BeliefPPG' else 'data/T04_HF6/grid_81.csv'
    sel=[z for z in cache[f] if z['endpoint']==r['endpoint'] and z['quantity']==r['quantity'] and ((z.get('score')=='BELIEF_'+r['score']) if r['estimator']=='BeliefPPG' else (z.get('arm')==r['estimator'].upper() and z.get('method')==r['score']))];vs=[num(z['value']) for z in sel if num(z['value']) is not None];assert len(sel)==int(r['grid_points'])==81 and len(vs)==int(r['finite_points']);eq(min(vs),r['minimum']);eq(max(vs),r['maximum']);assert rendered[i-1][5:7]==[mapping[i,'minimum'],mapping[i,'maximum']];assert rendered[i-1][8]==r['finite_points'];tc+=3
  else:
   assert len(rendered)==len(tr),(tf,len(rendered),len(tr))
   for i,r in enumerate(tr,1):
    for j,(k,v) in enumerate(r.items()):
     if num(v) is not None:
      assert (i,k) in mapping,(tf,i,k);assert rendered[i-1][j]==mapping[i,k],(tf,i,k,rendered[i-1][j],mapping[i,k]);tc+=1
  for i,r in enumerate(tr,1):
   for k,v in r.items():
    if num(v) is not None:assert (i,k) in mapping or (tf.stem=='S_grid_ranges' and k in ('grid_points','finite_points')),(tf,i,k)
 if tf.stem=='F3':
  svg=next((O/'figures').glob('F3*.svg')).read_text();actual=collections.Counter(re.findall(r'<!--\s*(.*?)\s*-->',svg));expected=collections.Counter(t['display'] for t in rr if t['item'].endswith(' cell') or t['item'].startswith('scale ') and t['item'].endswith(' label'));assert sum(expected.values())==332;assert all(actual[k]>=v for k,v in expected.items()),(expected-actual);labels=sum(expected.values())
 print(tf.name,'TRACE_PASS',len(rr),'TABLE_ROWS',len(tr))
for q in json.loads((O/'render_qa.json').read_text()):
 stem=O/'figures'/q['figure'];assert q['minimum_font_pt']>=8 and not q['text_outside_canvas'];assert q['width_in'] in (3.5,7.16)
 for suffix in ('.pdf','.svg','.png','.tiff','_gray.png'):assert (stem.parent/(stem.name+suffix)).is_file()
 assert '<image' not in stem.with_suffix('.svg').read_text(),stem
 for suffix in ('.png','.tiff','_gray.png'):
  with Image.open(stem.parent/(stem.name+suffix)) as im:
   assert im.width==round(q['width_in']*600);assert all(abs(d-600)<.02 for d in im.info['dpi']);assert suffix!='_gray.png' or im.mode=='L'
print('SOURCE_TRACE_ROWS',total,'TABLE_TRACE_CELLS',direct,'LATEX_NUMERIC_CELLS',tc,'F3_SVG_LABELS',labels)
print('EXPORT_CHECK_PASS 8 figures x 5 formats; vector SVG; 600 dpi; >=8 pt; no off-canvas rendered text')
print('TRACE_CHECK=PASS')
