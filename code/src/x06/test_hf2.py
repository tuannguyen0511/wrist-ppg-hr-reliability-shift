import tempfile,pathlib,importlib.util,csv,contextlib,io
from unittest.mock import patch
p=pathlib.Path(__file__).with_name('train_hf2.py');sp=importlib.util.spec_from_file_location('hf2',p);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
with tempfile.TemporaryDirectory() as tmp:
    m.ROOT=pathlib.Path(tmp);m.ST=m.ROOT/'X06_STAGE';st=m.ST;st.mkdir();(st/'fold_models').mkdir();w=st/'.work/S1';w.mkdir(parents=True)
    for n in ('raw_model.keras','inference_model.keras'):(w/n).write_text('trained fixture '+n)
    old=m.manifest(w);counts={s:2 for s in m.SUBJECTS};fake={'counts':counts,'test':'fixture'};m.atomic(st/'run_spec.json',fake);rid=m.sha(st/'run_spec.json');m.atomic(st/'checkpoint_ledger.json',{});m.atomic(st/'serialization_smoke.json',{'run_id':rid,'status':'PASS'});m.atomic(st/'progress.json',{'fold':'S1','status':'TRAINING','epoch':120,'best_epoch':70,'determinism':'ON','elapsed_minutes':57.6})
    log=m.ROOT/'logs/NCHU_5090_A01-X06-A2_20261125_235103_8386.log';log.parent.mkdir();log.write_text("AttributeError: 'SymbolicTensor' object has no attribute 'assign'\nFOLD_FAILED S1 RC=1\nSTOP_CHECKPOINTS_PRESERVED\n")
    calls=[];first=True
    def complete(u,mode):
        work=st/'.work'/u
        if u!='S1':
            for n in ('raw_model.keras','inference_model.keras'):(work/n).write_text('fixture')
        if u!='FINAL':m.write_oof(work,u,[70,71],[1,1],[2,2])
        m.atomic(work/'COMPLETE.json',{'run_id':rid,'fold':u,'epochs':120 if u=='S1' else 2,'best_epoch':70 if u=='S1' else 1,'wall_seconds':2,'determinism':mode,'files':m.manifest(work)})
    def mock_run(cmd,**kw):
        assert cmd[-1]=='recover_s1';calls.append('recover_s1');assert m.manifest(w)==old;complete('S1','ON')
    def mock_call(cmd):
        global first
        u,mode=cmd[-2:];calls.append(u);assert u!='S1'
        if u=='S3' and first:first=False;return 1
        complete(u,mode);return 0
    with patch.object(m,'preflight',lambda:fake),patch.object(m.subprocess,'run',mock_run),patch.object(m.subprocess,'call',mock_call),contextlib.redirect_stdout(io.StringIO()):
        try:m.coordinator()
        except RuntimeError as e:assert 'FOLD_FAILED S3' in str(e)
        else:raise AssertionError('stop expected')
        assert set(m.read(st/'checkpoint_ledger.json'))=={'S1','S2'}
        assert all(m.sha(m.unit_path('S1')/n)==h for n,h in old.items())
        assert m.sha(st/'run_spec.json')==rid
        m.coordinator();assert calls.count('recover_s1')==1 and calls.count('S2')==1
        h=m.read(st/'handoff.json');assert h['FOLDS_DONE']==15 and h['FINAL_MODEL_DONE']=='YES' and h['MATCHED_WINDOWS']==30 and h['UNMATCHED_WINDOWS']==0
        n=len(calls);m.coordinator();assert n==len(calls)
        (m.unit_path('S1')/'raw_model.keras').write_text('tamper')
        try:m.coordinator()
        except AssertionError as e:assert 'FINAL_STAGE_HASH_FAIL' in str(e)
        else:raise AssertionError('corruption not detected')
print('MOCK_S1_RECOVERY_NO_RETRAIN=PASS')
print('MOCK_ORIGINAL_MODEL_HASH_PRESERVED=PASS')
print('MOCK_ORIGINAL_RUN_SPEC_PRESERVED=PASS')
print('MOCK_16_UNIT_RESUME_AND_FINAL_IDEMPOTENCE=PASS')
print('MOCK_CORRUPTED_CHECKPOINT_REJECTED=PASS')
