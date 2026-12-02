import tempfile, pathlib, importlib.util, csv, json, contextlib, io
from unittest.mock import patch
spec=importlib.util.spec_from_file_location('a2',pathlib.Path(__file__).with_name('train.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
with tempfile.TemporaryDirectory() as tmp:
    m.ST=pathlib.Path(tmp)/'X06_STAGE'; counts={s:2 for s in m.SUBJECTS}; fake={'counts':counts,'test':'fixture only'}; calls=[]; first=[True]
    def mock_call(cmd):
        unit,mode=cmd[-2:];calls.append((unit,mode));w=m.ST/'.work'/unit
        if unit=='S3' and first[0]:first[0]=False;return 1
        if unit=='S4' and mode=='ON':m.atomic(w/'det_failure.json',{'type':'UnimplementedError','message':'deterministic op not implemented','phase':'runtime'});return 73
        for n in ('raw_model.keras','inference_model.keras'):(w/n).write_text('synthetic model placeholder')
        if unit!='FINAL':
            with (w/'oof.csv').open('w',newline='') as f:
                c=csv.writer(f);c.writerow(m.COLS);c.writerows([[unit,i,70,1,2] for i in range(counts[unit])])
        m.atomic(w/'COMPLETE.json',{'run_id':m.sha(m.ST/'run_spec.json'),'fold':unit,'epochs':2,'best_epoch':1,'wall_seconds':2,'determinism':mode,'files':m.manifest(w)})
        return 0
    with patch.object(m,'preflight',lambda:fake),patch.object(m.subprocess,'call',mock_call),patch.object(m.subprocess,'run',lambda *a,**k:None),contextlib.redirect_stdout(io.StringIO()):
        try:m.coordinator()
        except RuntimeError as e:assert 'FOLD_FAILED S3' in str(e)
        else:raise AssertionError('must stop')
        assert set(m.read(m.ST/'checkpoint_ledger.json'))=={'S1','S2'}
        m.coordinator();assert calls.count(('S1','ON'))==1 and calls.count(('S2','ON'))==1
        assert ('S4','OFF') in calls and ('S5','OFF') in calls
        h=m.read(m.ST/'handoff.json');assert h['MATCHED_WINDOWS']==30 and h['UNMATCHED_WINDOWS']==0 and h['FOLDS_DONE']==15 and h['FINAL_MODEL_DONE']=='YES'
        assert len(m.read(m.ST/'checkpoint_ledger.json'))==16
        n=len(calls);m.coordinator();assert len(calls)==n
        p=m.unit_path('S1')/'raw_model.keras';p.write_text('corrupt')
        try:m.coordinator()
        except AssertionError as e:assert 'FINAL_STAGE_HASH_FAIL' in str(e)
        else:raise AssertionError('corruption not caught')
print('MOCK_16_UNIT_WORKFLOW=PASS')
print('MOCK_INTERRUPTION_RESUME=PASS')
print('MOCK_DETERMINISM_FALLBACK=PASS')
print('MOCK_OOF_GRID_30_ROWS=PASS')
print('MOCK_FINAL_IDEMPOTENCE=PASS')
print('MOCK_CORRUPTED_CHECKPOINT_REJECTED=PASS')
