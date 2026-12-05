"""NCHU_5090_A01-T03B. G1 DaLiA-only; no source files overwritten.
Run via run_t03b.sh. Director: G2 gate stays pending regardless technical PASS.
"""
from __future__ import annotations
import argparse, csv, io, json, os, pathlib, sys, platform, time, datetime, traceback
import numpy as np
import pandas as pd
from scipy import signal
from common import (PID,TASK,PLAN_SHA,NA,SEED,MOS_NAMES,T03_NAMES,SUBS,sha,safe_text,safe_json,
  safe_bytes,safe_csv,ck_write,ck_verified,guard_install,context,t03_table,readonly_pickle,audit_write,
  make_review_bundle,output_manifest)
from features import subject_moscato,subject_fft
from modeling import nested_oof, summarise_source

SCRIPT_DIR=pathlib.Path(__file__).parent
SCRIPT_SHA=sha(pathlib.Path(__file__))
CODE_VERSION={name:sha(SCRIPT_DIR/name) for name in ['common.py','features.py','modeling.py','cnn.py','pipeline.py']}


def data_subject(path,expected):
    # Only wrist BVP and ACC, not DaLiA ECG signals nor HR labels from pkl.
    d=readonly_pickle(path);w=d['signal']['wrist']
    import algorithms
    bvp=algorithms.resample25(np.asarray(w['BVP'],float).ravel(),64)
    acc=algorithms.resample25(np.asarray(w['ACC'],float),32)  # Stored in g; see CORRECTION.md.
    if acc.ndim!=2 or acc.shape[1]!=3 or len(bvp)<(expected-1)*50+200 or len(acc)<(expected-1)*50+200:
        raise RuntimeError('DALIA_WINDOW_SIGNAL_LENGTH_MISMATCH:'+path.stem)
    return bvp,acc


def bytes_array(a):
    b=io.BytesIO();np.save(b,a,allow_pickle=False);return b.getvalue()


def do_features(paths,rows,out):
    cache=out/'checkpoints';cache.mkdir(parents=True,exist_ok=True)
    mfiles=[];ffiles=[]
    for i,p in enumerate(paths,1):
        sid=p.stem;rr=rows[rows.subject==sid]; n=len(rr)
        meta=dict(subject=sid,n_windows=n,pkl_sha256=sha(p),code=CODE_VERSION,
                  t03_windows_sha256=sha(out.parent/'T03'/'windows_dalia.csv'))
        fp=cache/f'moscato_{sid}.csv';sp=cache/f'fft_{sid}.npy'
        if not ck_verified(fp,meta) or not ck_verified(sp,meta):
            bvp,acc=data_subject(p,n)
            if not ck_verified(fp,meta):
                f=subject_moscato(bvp,acc,n)
                table=pd.DataFrame(f,columns=MOS_NAMES)
                table.insert(0,'window_i',rr.window_i.to_numpy(int));table.insert(0,'subject',sid)
                ck_write(fp,table.to_csv(index=False,na_rep=NA,float_format='%.12g',lineterminator='\n').encode(),meta)
            if not ck_verified(sp,meta):
                arr=subject_fft(bvp,acc,n)
                ck_write(sp,bytes_array(arr),meta)
        mfiles.append(fp);ffiles.append(sp)
        print(f'T03B_MOSCATO_AND_FFT_SUBJECT {i}/15 {sid} windows={n}',flush=True)
    features=pd.concat([pd.read_csv(p,na_values=[NA]) for p in mfiles],ignore_index=True)
    if len(features)!=len(rows):raise RuntimeError('MOSCATO_ROWS_MISMATCH')
    if not np.array_equal(features.subject.to_numpy(),rows.subject.to_numpy()) or not np.array_equal(features.window_i.to_numpy(),rows.window_i.to_numpy()):
        raise RuntimeError('MOSCATO_T03_WINDOWS_ID_MISMATCH')
    if len(MOS_NAMES)!=13:raise RuntimeError('DIRECTOR_FEATURE_NAMES_INTERNAL_MISMATCH')
    safe_csv(out/'moscato_features.csv',features)
    print('T03B_MOSCATO_ADAPT_NAMES=13 DIRECTOR_DECLARED_14_CONFLICT_REQUIRES_G2_REVIEW',flush=True)
    print('T03B_MOSCATO_FEATURES_PASS rows='+str(len(features)),flush=True)
    return features,ffiles


def stage_scores(X,labels,subjects,eligible,boxcox,stage,out):
    dest=out/'checkpoints'/stage;dest.mkdir(parents=True,exist_ok=True)
    fingerprint=dict(code=CODE_VERSION,stage=stage,subjects=SUBS,
        t03_windows_sha256=sha(out.parent/'T03'/'windows_dalia.csv'),
        features_sha256=sha(out/'moscato_features.csv'))
    def locations(user):
        p=dest/(user+'.json');meta=dict(fingerprint=fingerprint,subject=user)
        return p,meta
    def load(user):
        p,meta=locations(user)
        if not ck_verified(p,meta):return None
        obj=json.loads(p.read_text('utf-8'))
        return np.array(obj['score'],dtype=float),obj['fold']
    def save(user,score,fold):
        p,meta=locations(user)
        ck_write(p,(json.dumps(dict(score=[float(x) for x in score],fold=fold),sort_keys=True,allow_nan=False)+'\n').encode(),meta)
    scores,folds,model=nested_oof(X,labels,subjects,eligible,boxcox,checkpoint_cb=save,load_callback=load,repeat_prefix=stage)
    return scores,folds,model


def get_thresholds(score_dict,sub,valid,missing,alg,stage):
    result={}
    for name,score in score_dict.items():
        if name=='NONE':result[name]={'tau':None,'reason':'CONSTANT_SCORE_RANK_TIES_BY_TIMESTAMP'};continue
        tau,coverage=alg.score_threshold(score,sub,valid,missing)
        result[name]=dict(tau=float(tau),subject_weighted_coverage=float(coverage),target=0.8,tolerance=.001)
        print(f'T03B_TAU {stage} {name} {tau:.12g} coverage={coverage:.9f}',flush=True)
    return result


def write_reporting(root,out,status,details):
    import torch
    rep=root/'reports'/'NCHU_5090_A01-T03B_REPORT.md'
    gate=details.get('cnn_reproduction_gate','NOT_RUN')
    metrics=details.get('source_p90_all',{})
    tau=details.get('thresholds',{})
    lines=[f'# EXECUTOR REPORT | {TASK}','',f'- PROJECT_ID: {PID}',f'- TASK_ID: {TASK}',f'- TECHNICAL_STATUS: {status}',
      f'- G1_FROZEN_PLAN_SHA256: {PLAN_SHA}',
      f'- G2_STATUS: PENDING_DIRECTOR',
      f'- CNN_REPRODUCTION_GATE: {gate}',
      f'- CNN_SUBJECT_MEAN_OOF_MAE_BPM: {details.get("cnn_subject_mae_bpm","NOT_AVAILABLE")}',
      f'- CNN_REISS_2019_PUBLISHED_9_99_GAP_BPM: {details.get("cnn_gap_9_99_bpm","NOT_AVAILABLE")}',
      f'- CNN_REISS_2019_PUBLISHED_7_65_GAP_BPM: {details.get("cnn_gap_7_65_bpm","NOT_AVAILABLE")}',
      '- MOSCATO_ADAPT_FEATURES: 13 named; Director order labels as 14. NOT_RECONCILED, G2 review required.',
      '- MOSCATO_ADAPT: independently implemented operational subset; not a reproduction of Moscato 2022.',
      '- T03_FROZEN_OUTPUTS: hash-verified and unchanged; T03 parameters, scores, tau not modified.',
      '- GALAXYPPG_FILES_OPENED: 0 (guarded); HR.csv/IBI.csv: 0',
      f'- ENVIRONMENT: Python={sys.version.split()[0]}, NumPy={np.__version__}, pandas={pd.__version__}, Torch={torch.__version__}, CUDA={torch.version.cuda}, platform={platform.platform()}',
      '- TIMING_SUBSECOND_NOT_VERIFIED: remains limitation from G0; no GalaxyPPG access.',
      f'- SCRIPT_SHA256: {SCRIPT_SHA}',
      '', '## Thresholds', '']
    lines.append('```json');lines.append(json.dumps(tau,indent=2,sort_keys=True));lines.append('```')
    lines+=['','## Source-arm P90@80% and CI95','', '| Arm | Method | P90 (bpm) | CI95 (bpm) |','|---|---|---:|---|']
    for label,d in sorted(metrics.items()):
        lines.append(f'| {label.split(":")[0]} | {label.split(":")[1]} | {d.get("p90_bpm",NA)} | [{d.get("low",NA)}, {d.get("high",NA)}] |')
    lines+=['','## Deviations and implementation conventions','',
      'See `outputs/T03B/deviations.md`. Parameter count and CNN environment in `outputs/T03B/config_t03b.yaml`.',
      '', '## Full recorded counts and hashes','',
      'See `outputs/T03B/SHA256SUMS.txt` and checkpoint manifest JSON files.',
      '', '## DIRECTOR HANDOFF | NCHU_5090_A01-T03B | G2 DECISION REQUIRED', '',
      f'- Workspace: `{root}`',f'- Report: `{rep}`',f'- Results: `{out}`',
      '- Pre-registered reproduction gate: OOF CNN subject-mean MAE <= 9.99 bpm. ' + str(gate),
      '- Verify the explicitly listed 13 MOSCATO_ADAPT features against the order phrase "14 in total"; do not invent a feature.',
      '- Review any retained CNN selective cross-fitting dependence limitation.',
      '- Review T03B models, tau and source-arm results before any G2 lock.',
      '- GalaxyPPG remains LOCKED; T04 is not authorised by this report.',
      '- Decision requested: approve G2 or issue explicit amendment/STOP; Executor does not decide.', '']
    safe_text(rep,'\n'.join(lines))
    return rep


def terminate(root,out,opened,status,details,code):
    audit_write(out,opened)
    safe_text(out/'config_t03b.yaml',
      f'project_id: {PID}\ntask_id: {TASK}\nplan_sha256: {PLAN_SHA}\nsource: PPG-DaLiA only\n'
      'moscato_named_features: 13\nmoscato_director_reported_count: 14\n'
      'resample_hz: 25\nwindow_s: 8\nstride_s: 2\n'
      'cnn_training_steps: 15000\ncnn_batch: 128\ncnn_repetitions: 7\ncnn_validation_every_steps: 250\n'
      'cnn_learning_rate: 0.001\nbootstrap_resamples: 2000\nbootstrap_seed: 20261120\n'
      f'status: {status}\n')
    deviations=(
      '# T03B source and protocol deviations\n\n'
      '- [M] Moscato et al., Sensors (2022), DOI 10.3390/s22155831; license CC BY 4.0 for paper, not code copied.\n'
      '- [R] Reiss et al., Sensors (2019), DOI 10.3390/s19143079; no original code copied.\n'
      '- MOSCATO_ADAPT is a new implementation, not original [M] reproduction.\n'
      '- CONFLICT: Director calls A3 "14 in total" but enumerates exactly 13 feature names (2 ACC + 11 PPG). No 14th fabricated; Director review before G2.\n'
      '- Five amplitude-dependent [M] features excluded: Amplitude, TroughDepth, MedianPulse_noZ, MeanPulse_noZ, StdPulse_noZ.\n'
      '- SNR_Moody excluded: definition NOT_REPORTED in [M].\n'
      '- [OPS] PPG order-2 Butterworth 0.5-8 Hz replaces [M] 0.5-12 Hz at 64 Hz. Filter full recording.\n'
      '- [OPS] Foot=min between peaks; prominence=.25*window SD; min peak distance=60/210 s.\n'
      '- [OPS] Pulse z-score, 50-point resample for SigSim, 16-bin [-4,4] entropy, foot-foot width, window median of pulse SQIs.\n'
      '- [OPS] Spectral SNR ±0.15 Hz peak and second harmonic, denominator remaining 0.5-8 Hz; RelPower numerator 1-2.25 Hz. These are window-level spectral SQIs.\n'
      '- [OPS] Peak2peakACC/MeanACC from bandpassed 0.025-10 Hz magnitude in g.\n'
      '- [OPS] Box-Cox shift by |min_train|+1e-6; nonpositive test-fold shifted samples clamped at 1e-6 without refitting.\n'
      '- [M] NCA/Q-SVM excluded to preserve T03 logistic model, nested LOSO and tuning budget.\n'
      '- [OPS] FFT spectra absolute magnitude with zero padding to 6400, bins 0..1024 (0-4 Hz). Each channel z-normalised.\n'
      '- [OPS] At start of subject recording, repeat earliest window to supply seven FFT frames. Activity transitions are not treated as new recording starts.\n'
      '- [R] CNN L1 loss uses T03 HR_ECG not dataset HR labels. Adam lr=1e-3 [OPS, not reported in [R]].\n'
      '- [OPS] Validation every 250 iterations; best checkpoint selected among validation evaluations, including final step. Exactly 15000 update iterations/model.\n'
      '- [R] 7 repetitions per outer LOSO fold and 7 final models; B4 threshold <=9.99 bpm, with gap to published 7.65 bpm reported.\n'
      '- CNN selective labels are based on CNN OOF predictions. Cross-fitting does NOT remove all second-order dependence: subject k may train CNN labels for other subjects.\n'
      '- No GalaxyPPG access; T04 locked until Director G2 decision.\n'
    )
    safe_text(out/'deviations.md',deviations)
    safe_json(out/'result_status.json',dict(task=TASK,status=status,exit_code=code,details=details))
    output_manifest(out)
    rep=write_reporting(root,out,status,details)
    bundle=make_review_bundle(root,out,rep)
    print('T03B_TECHNICAL_STATUS',status,flush=True)
    print('T03B_REPORT_PATH',rep,flush=True)
    print('T03B_REVIEW_BUNDLE_PATH',bundle,flush=True)
    return code


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--shared',required=True);p.add_argument('--package-dir',required=True)
    a=p.parse_args(argv)
    opened=guard_install();root,shared,t03,paths=context(a.root,a.shared,pathlib.Path(a.package_dir))
    sys.path.insert(0,str(root/'src'/'t03'))
    import algorithms
    rows=t03_table(t03);out=root/'outputs'/'T03B';out.mkdir(parents=True,exist_ok=True)
    details=dict(n_subjects=15,n_windows=len(rows),ecg_valid_windows=int(rows.ecg_valid.sum()),
                 director_feature_count_conflict='13_EXPLICIT_NAMES_VS_14_STATED')
    print('T03B_PHASE MOSCATO',flush=True)
    mos,ffiles=do_features(paths,rows,out)
    sub=rows.subject.to_numpy(str);valid=rows.ecg_valid.to_numpy(bool)
    missing=rows.ppg_missing.to_numpy(bool);eligible=valid&(~missing)
    err_welch=rows.err_bpm.to_numpy(float)
    y=np.where(eligible,(err_welch>5).astype(int),-1)
    X=mos[MOS_NAMES].to_numpy(float)
    print('T03B_PHASE MOSCATO_NESTED_LOSO',flush=True)
    mos_oof,mos_folds,mos_model=stage_scores(X,y,sub,eligible,True,'welch_moscato',out)
    mos['score_MOSCATO_ADAPT']=mos_oof
    # The frozen stage moscato_features.csv is immutable. OOF scores have their own file.
    safe_csv(out/'moscato_oof_scores.csv',pd.DataFrame(dict(subject=rows.subject,window_i=rows.window_i,score_MOSCATO_ADAPT=mos_oof)))
    scores_w={'MOSCATO_ADAPT':mos_oof}
    thresholds_w=get_thresholds(scores_w,sub,valid,missing,algorithms,'WELCH')
    details['thresholds']={'WELCH':thresholds_w}
    sum_w,curve_w=summarise_source(rows,'WELCH',scores_w,err_welch,missing,thresholds_w,algorithms)
    details['source_p90_all']={r['arm']+':'+r['method']:{'p90_bpm':r.get('p90_bpm'), 'low':r.get('p90_ci_low_bpm'),
                 'high':r.get('p90_ci_high_bpm')} for r in sum_w if r.get('scope')=='ALL'}
    # MOS stage finished before CNN gate, as demanded.
    safe_json(out/'welch_moscato_folds.json',mos_folds)
    print('T03B_PHASE CNN_LOSO',flush=True)
    try:
        from cnn import all_gpu_data,train_one,predict,DeepPPG,STEPS,BATCH,VAL_EVERY,LR
        import torch
        spectra=np.concatenate([np.load(p,mmap_mode='r',allow_pickle=False) for p in ffiles],axis=0)
        device,sp,h,device_meta=all_gpu_data(spectra,sub)
        targets=torch.as_tensor(np.nan_to_num(rows.HR_ECG.to_numpy(float),nan=0.),dtype=torch.float32,device=device)
        print('T03B_GPU_PREFLIGHT_PASS',json.dumps(device_meta,sort_keys=True),flush=True)
        cnn_oof=np.full(len(rows),np.nan,dtype=float);cnn_folds=[]
        for i,subject in enumerate(SUBS,1):
            preds=[];fold_items=[]; train_users=[s for s in SUBS if s!=subject]
            for r in range(7):
                seed=20261121+r
                rng=np.random.default_rng(seed);chosen=sorted(rng.choice(train_users,size=2,replace=False).tolist())
                train_users2=[s for s in train_users if s not in chosen]
                tr_ix=np.flatnonzero(valid&np.isin(sub,train_users2))
                va_ix=np.flatnonzero(valid&np.isin(sub,chosen))
                te_ix=np.flatnonzero(sub==subject)
                if subject in chosen or subject in train_users2:raise RuntimeError('CNN_OUTER_SUBJECT_LEAKAGE')
                meta={'subject':subject,'rep':r,'seed':seed,'train_subjects':train_users2,'validation_subjects':chosen,
                      'held_out':subject,'n_train':int(len(tr_ix)),'n_val':int(len(va_ix)),
                      'code':CODE_VERSION,'t03_windows_sha256':sha(t03/'windows_dalia.csv'),
                      'cnn_shape':[7,4,1025],'total_steps':15000,'batch':128,'lr':.001,'val_every':250}
                weight,rec=train_one(sp,h,targets,tr_ix,va_ix,out/'checkpoints'/'cnn_loso'/subject/f'rep{r:02}',seed,meta,device)
                preds.append(predict(weight,sp,h,te_ix,device))
                fold_items.append({**rec,'rep':r,'validation_subjects':chosen,'train_subjects':train_users2,
                                   'checkpoint':str(weight.relative_to(out))})
            cnn_oof[sub==subject]=np.mean(np.stack(preds),axis=0)
            cnn_folds.append(dict(subject=subject,repetitions=fold_items,n_test=int(np.sum(sub==subject))))
            print(f'T03B_CNN_SUBJECT_COMPLETE {i}/15 {subject}',flush=True)
        if not np.all(np.isfinite(cnn_oof[valid])):raise RuntimeError('CNN_OOF_NONFINITE_VALID')
        err_cnn=np.abs(cnn_oof-rows.HR_ECG.to_numpy(float));err_cnn[~valid]=np.nan
        avg=float(np.mean([np.mean(err_cnn[(sub==sid)&valid]) for sid in SUBS]))
        safe_csv(out/'cnn_oof.csv',pd.DataFrame(dict(subject=rows.subject,window_i=rows.window_i,ecg_valid=rows.ecg_valid,
           HR_ECG_bpm=rows.HR_ECG,HR_CNN_bpm=cnn_oof,err_CNN_bpm=err_cnn)))
        safe_json(out/'cnn_folds.json',cnn_folds)
        details.update(gpu=device_meta,cnn_subject_mae_bpm=avg,cnn_gap_9_99_bpm=avg-9.99,cnn_gap_7_65_bpm=avg-7.65,
                       cnn_reproduction_gate='PASS' if avg<=9.99 else 'STOP')
        print('T03B_REPRO_GATE',details['cnn_reproduction_gate'],'subject_mean_mae_bpm',f'{avg:.9f}',flush=True)
        if avg>9.99:
            safe_json(out/'thresholds_t03b.json',{'WELCH':thresholds_w,'CNN':'NOT_RUN_REPRO_GATE_STOP'})
            safe_csv(out/'source_arm_summary_t03b.csv',pd.DataFrame(sum_w))
            safe_csv(out/'risk_coverage_t03b.csv',pd.DataFrame(curve_w))
            safe_json(out/'models_cnn_arm.json',dict(welch_moscato=mos_model,cnn_arm='NOT_RUN_REPRO_GATE_STOP'))
            rc=terminate(root,out,opened,'STOP_AT_CNN_REPRODUCTION_GATE',details,20)
            print('T03B_STOP_GATE EXIT_CODE=20',flush=True)
            return rc
        print('T03B_PHASE CNN_FINAL',flush=True)
        final_weights=[]; final_recs=[]
        for r in range(7):
            seed=20261121+r;rng=np.random.default_rng(seed)
            chosen=sorted(rng.choice(SUBS,size=2,replace=False).tolist())
            users=[s for s in SUBS if s not in chosen]
            tr_ix=np.flatnonzero(valid&np.isin(sub,users));va_ix=np.flatnonzero(valid&np.isin(sub,chosen))
            meta=dict(repetition=r,seed=seed,train_subjects=users,validation_subjects=chosen,held_out='NONE',
               n_train=int(len(tr_ix)),n_val=int(len(va_ix)),code=CODE_VERSION,
               t03_windows_sha256=sha(t03/'windows_dalia.csv'),cnn_shape=[7,4,1025],total_steps=15000,batch=128,lr=.001,val_every=250)
            weight,rec=train_one(sp,h,targets,tr_ix,va_ix,out/'cnn_final'/f'rep{r:02}',seed,meta,device)
            final_weights.append(str(weight.relative_to(out)))
            final_recs.append({**rec,'weight_path':str(weight.relative_to(out)),'validation_subjects':chosen,'train_subjects':users})
            print(f'T03B_CNN_FINAL_COMPLETE {r+1}/7',flush=True)
        safe_json(out/'cnn_final'/'index.json',dict(repetitions=final_recs))
        print('T03B_PHASE CNN_ARM',flush=True)
        y_cnn=np.where(valid,(err_cnn>5).astype(int),-1)
        X_combined=rows[T03_NAMES].to_numpy(float)
        combined_oof,combined_folds,combined_model=stage_scores(X_combined,y_cnn,sub,valid,False,'cnn_combined',out)
        mos_cnn_oof,mos_cnn_folds,mos_cnn_model=stage_scores(X,y_cnn,sub,valid,True,'cnn_moscato',out)
        score_cnn=dict(NONE=np.ones(len(rows)),ACC=rows.score_ACC.to_numpy(float),
                       PPG_SQI=rows.score_PPG_SQI.to_numpy(float),
                       COMBINED=combined_oof,MOSCATO_ADAPT=mos_cnn_oof)
        thresholds_c=get_thresholds(score_cnn,sub,valid,np.zeros(len(rows),bool),algorithms,'CNN')
        sum_c,curve_c=summarise_source(rows,'CNN',score_cnn,err_cnn,np.zeros(len(rows),bool),thresholds_c,algorithms)
        safe_csv(out/'source_arm_summary_t03b.csv',pd.DataFrame(sum_w+sum_c))
        safe_csv(out/'risk_coverage_t03b.csv',pd.DataFrame(curve_w+curve_c))
        safe_json(out/'thresholds_t03b.json',{'WELCH':thresholds_w,'CNN':thresholds_c})
        safe_json(out/'models_cnn_arm.json',dict(welch_moscato=mos_model,cnn_combined=combined_model,
                cnn_moscato=mos_cnn_model,cnn_combined_folds=combined_folds,cnn_moscato_folds=mos_cnn_folds,
                final_cnn_weights=final_weights,crossfit_limitation='subject k may enter CNN training used for other subjects labels'))
        details['thresholds']={'WELCH':thresholds_w,'CNN':thresholds_c}
        mains=[r for r in sum_w+sum_c if r.get('scope')=='ALL']
        details['source_p90_all']={r['arm']+':'+r['method']:{'p90_bpm':r.get('p90_bpm'),
                       'low':r.get('p90_ci_low_bpm'),'high':r.get('p90_ci_high_bpm')} for r in mains}
        rc=terminate(root,out,opened,'PASS_TECHNICAL_G2_PENDING',details,0)
        print('T03B_TASK_PASS EXIT_CODE=0 G2_PENDING_DIRECTOR',flush=True)
        return rc
    except Exception as exc:
        print('T03B_CNN_ERROR',type(exc).__name__,str(exc),flush=True)
        raise

if __name__=='__main__':
    try:sys.exit(main())
    except Exception as exc:
        print('T03B_TASK_FAIL',type(exc).__name__,str(exc),flush=True)
        traceback.print_exc()
        sys.exit(21)
