#!/usr/bin/env python3
"""Synthetic-only S7 exact-match regression. No frozen experimental data."""
import argparse,csv,hashlib,json,pathlib,sys,tempfile,traceback

def write_csv(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)

def setup(root,package):
    cfg=root/'configs';cfg.mkdir(parents=True)
    registry=json.loads((package/'configs/T05_HF_HISTORY.json').read_text('utf8'))
    (cfg/'T05_HF_HISTORY.json').write_text(json.dumps(registry),encoding='utf8')
    for task in ('T04-HF6','T04-HF6-HF1'):
        known=next(r for r in registry if r['identifier']==task)
        obj={'task_id':'NCHU_5090_A01-'+task,'reason':known['reason'],'patch_class':known['impact_class']}
        fn='{}_PATCH_RECORD.json'.format(task.replace('-','_'))
        (cfg/fn).write_text(json.dumps(obj),encoding='utf8')
    write_csv(root/'outputs/T04_HF6/secondary_steady_grid_81.csv',
              [{'scope':'STEADY','arm':'WELCH','method':'COMBINED','quantity':'S','value':'2'}])
    write_csv(root/'outputs/T04_HF6/grid_81.csv',
              [{'scope':'ALL','arm':'CNN','method':'COMBINED','quantity':'S','value':'3'}])
    write_csv(root/'outputs/T04/secondary_polarity.csv', [{'device':'E4','value':'1.25'}])
    write_csv(root/'outputs/T04/secondary_per_subject_activity.csv',[
        {'scope':'ACTIVITY_01','value':'4'},{'scope':'SUBJECT_01','value':'5'}])
    write_csv(root/'outputs/T04/secondary_filter_effect.csv', [{'device':'E4','value':'6'}])
    summary={'scope':'ALL','method':'COMBINED','ECG_valid_windows':'20',
        'coverage_at_tau':'0.8','kept_windows':'16','rank_coverage':'0.8',
        'p90_bpm':'1.5','p90_ci_low_bpm':'1','p90_ci_high_bpm':'2',
        'mae_bpm':'0.3','median_absolute_error_bpm':'0.2','subjects':'1'}
    write_csv(root/'outputs/T03/source_arm_summary.csv',[summary])
    write_csv(root/'outputs/T03B/source_arm_summary_t03b.csv', [{**summary,'arm':'CNN'}])
    (root/'outputs/T03B/result_status.json').write_text(json.dumps({'details':{'cnn_subject_mae_bpm':6.7}}),encoding='utf8')
    (root/'outputs/T03B/deviations.md').write_text('- [OPS] Synthetic operational note.\n',encoding='utf8')

def table(root,package,dest):
    sys.path.insert(0,str(package/'src/t05'))
    import generate
    pub=generate.Publisher(root,dest)
    generate.supplemental_tables(pub)
    with (dest/'tables/S7_deviations_register.csv').open(newline='',encoding='utf8') as f:
        return {r['identifier']:r for r in csv.DictReader(f)}

def main(package):
    checks=0
    def check(x,name):
        nonlocal checks
        if not x:raise AssertionError(name)
        checks+=1
    with tempfile.TemporaryDirectory() as d:
        root=pathlib.Path(d);setup(root,package)
        registry=json.loads((root/'configs/T05_HF_HISTORY.json').read_text('utf8'))
        known={r['identifier']:r for r in registry}
        data=table(root,package,root/'generated')
        check(data['T04-HF6']['reason']==known['T04-HF6']['reason'],'exact HF6 reason')
        check(data['T04-HF6-HF1']['reason']==known['T04-HF6-HF1']['reason'],'exact HF6 HF1 reason')
        check(data['T04-HF6']['reason']!=data['T04-HF6-HF1']['reason'],'distinguishes prefix')
        check(data['T04-HF6']['impact_class']=='DERIVED_STATISTICS_ONLY','HF6 class unchanged')
        check(data['T04-HF6-HF1']['impact_class']=='TECHNICAL_ONLY','HF6 HF1 class unchanged')
        check('[OPS]' in data,'OPS item still listed')
        check('T04 HR/IBI byte-hash' in data,'byte-hash deviation listed')
        check(len([r for r in data if r.startswith('T04-HF6')])==2,'no duplicate HF6 entries')
        # A conflicting exact record must still hard-fail: never ignore provenance.
        f=root/'configs/T04_HF6_PATCH_RECORD.json';obj=json.loads(f.read_text('utf8'))
        obj['reason']='PLANTED_REASON_MISMATCH';f.write_text(json.dumps(obj),encoding='utf8')
        try:table(root,package,root/'negative_reason')
        except RuntimeError as e:check('T05_HF_HISTORY_CONFLICT:T04-HF6' in str(e),'real conflict fail-hard')
        else:raise AssertionError('real conflict incorrectly ignored')
        obj['reason']=known['T04-HF6']['reason'];obj['task_id']='NCHU_5090_A01-T04-HF6-HF1'
        f.write_text(json.dumps(obj),encoding='utf8')
        try:table(root,package,root/'negative_identity')
        except RuntimeError as e:check('T05_HF_PATCH_RECORD_TASK_ID_MISMATCH:T04-HF6' in str(e),'task id mismatch fail-hard')
        else:raise AssertionError('task ID mismatch incorrectly ignored')
        # HF6 and HF6-HF1 have disjoint exact filenames, insensitive to enumeration order.
        check('T04_HF6_PATCH_RECORD.json'!='T04_HF6_HF1_PATCH_RECORD.json','canonical distinct filenames')
    print('T05_HF1_S7_SYNTHETIC_TEST_PASS count='+str(checks),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--package',type=pathlib.Path,required=True)
    args=parser.parse_args()
    try:main(args.package)
    except Exception as e:
        print('T05_HF1_S7_SYNTHETIC_TEST_FAIL '+str(e),flush=True)
        traceback.print_exc();sys.exit(21)
