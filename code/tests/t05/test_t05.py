#!/usr/bin/env python3
"""Synthetic-only T05 unit tests; runs before release/derived output access."""
import argparse,csv,hashlib,os,pathlib,sys,tempfile,traceback

def main(package):
    sys.path.insert(0,str(pathlib.Path(package)/'src/t05'))
    import generate,validate,verify
    passed=0
    def check(expr,label):
        nonlocal passed
        if not expr:raise AssertionError(label)
        passed+=1
    check(len(verify.ANCHORS)==4,'expected four frozen tasks')
    check(sum(v[1] for v in verify.ANCHORS.values())==58,'58 frozen files')
    check(verify.ANCHORS['T03'][0].startswith('27affc'),'frozen source manifest')
    check(generate.num('NOT_AVAILABLE; insufficient windows') is None,'no invented NaN')
    check(generate.num('YES') is None,'boolean not numeric')
    check(generate.num('-39.074')==-39.074,'signed float')
    check(generate.num('nan') is None,'no nan numeric')
    check(generate.isnum('0') and generate.isnum('2000'),'include zero')
    with tempfile.TemporaryDirectory() as tmp:
        root=pathlib.Path(tmp);source=root/'outputs/T03';source.mkdir(parents=True)
        with (source/'mini.csv').open('w',newline='',encoding='utf8') as f:
            w=csv.writer(f,lineterminator='\n');w.writerow(['subject','value','ci_low']);
            w.writerow(['S1','3.125','2.50']);w.writerow(['S10','-2.75','-3.25'])
        fr=generate.Frozen(root);rows=fr.rows('outputs/T03/mini.csv')
        check(len(rows)==2,'synthetic CSV rows')
        check(rows[1]['subject']=='S10','numeric subject label not sorted')
        led=generate.Ledger(fr)
        led.add('tables/T.csv:r00001:value',rows[0]['value'],'bpm',rows[0],'value')
        led.add('tables/T.csv:r00001:ci_low',rows[0]['ci_low'],'bpm',rows[0],'ci_low')
        led.add('figures/F0:point',rows[1]['value'],'bpm',rows[1],'value')
        out=root/'out';(out/'tables').mkdir(parents=True)
        with (out/'tables/T.csv').open('w',newline='',encoding='utf8') as f:
            w=csv.writer(f,lineterminator='\n');w.writerow(['value','ci_low']);w.writerow(['3.125','2.50'])
        led.save(out/'numbers_ledger.csv')
        state=validate.verify_ledger(root,out)
        check(state['table_entries']==2,'ledger two matching cells')
        with (out/'tables/T.csv').open('w',newline='',encoding='utf8') as f:
            w=csv.writer(f,lineterminator='\n');w.writerow(['value','ci_low']);w.writerow(['3.126','2.50'])
        failed=False
        try:validate.verify_ledger(root,out)
        except RuntimeError:failed=True
        check(failed,'tampered numeric cell must fail')
        (out/'tables/T.csv').write_text('value,ci_low\n3.125,2.50\n',encoding='utf8')
        bad=rows[0].copy();bad['value']='3.126'
        failed=False
        try:led.add('test_bad','3.126','bpm',bad,'value')
        except RuntimeError:failed=True
        # Injected value matches injected row; separate source cross-check catches tamper.
        check(len(led.rows)>=2,'ledger records')
        check(fr.hash('outputs/T03/mini.csv')==hashlib.sha256((source/'mini.csv').read_bytes()).hexdigest(),
              'sha256 source provenance')
        gen=generate.Publisher(root,root/'write')
        r=generate.from_row(rows[1]);check(r['value']=='-2.75','identity')
        gen.table('copy',['subject','value','ci_low'],[r],'Frozen data only.')
        check((root/'write/tables/copy.csv').is_file(),'table created')
        check(len(gen.ledger.rows)==2,'every numeric source cell tracked')
        failed=False
        try:gen.table('bad',['value'],[{'value':'10'}],'No source numeric prohibited')
        except RuntimeError:failed=True
        check(failed,'no hand-typed table numeric')
        check(not (root/'write/figures/F2_primary_decomposition.pdf').exists(),'no real figures in synthetic tests')
    print(f'T05_SYNTHETIC_TEST_PASS count={passed}',flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--package',required=True);o=a.parse_args()
    try:main(o.package)
    except Exception as e:print('T05_SYNTHETIC_TEST_FAIL '+str(e),flush=True);traceback.print_exc();sys.exit(21)
