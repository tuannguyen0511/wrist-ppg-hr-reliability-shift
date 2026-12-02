#!/usr/bin/env python3
"""Synthetic-only preflight tests for T04-HF6; no access to derived study files."""
from __future__ import annotations
import itertools
import os
import pathlib
import sys
import tempfile
import numpy as np
import pandas as pd

HERE=pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0,str(HERE/'src/t04_hf6'))
from patch import bootstrap_p90_idmap,check_bootstrap_guard,compare_and_patch_grid,patch_flags


def expect_failure(operation,token):
    try:operation()
    except RuntimeError as exc:
        if token in str(exc):return
        raise AssertionError('WRONG_FAILURE:'+str(exc)) from exc
    raise AssertionError('EXPECTED_FAILURE_NOT_RAISED:'+token)


def synthetic_grid():
    rows=[]
    for de,dg,arm,method,endpoint,quantity in itertools.product(
            range(-4,5),range(-4,5),('WELCH','CNN'),
            ('NONE','ACC','PPG_SQI','COMBINED','MOSCATO_ADAPT'),('E1','E2'),
            ('S','T_E4','T_GW5','delta_cohort','delta_device','delta_total')):
        isaffected=endpoint=='E2' and quantity in ('S','delta_cohort','delta_total')
        rows.append(dict(scope='ALL',delta_e4_s=str(de),delta_gw5_s=str(dg),arm=arm,method=method,
                         endpoint=endpoint,quantity=quantity,value='1',
                         ci_low='NOT_AVAILABLE; insufficient' if isaffected else '0.5',
                         ci_high='NOT_AVAILABLE; insufficient' if isaffected else '1.5',
                         unit='pp' if endpoint=='E1' else 'bpm',
                         paired_ecg_valid_windows='10',paired_subjects='23',source_subjects='15',galaxy_subjects='23'))
    orig=pd.DataFrame(rows)
    fresh=orig.copy(deep=True)
    affected=(fresh.endpoint=='E2')&fresh.quantity.isin(('S','delta_cohort','delta_total'))
    fresh.loc[affected,'ci_low']=0.7
    fresh.loc[affected,'ci_high']=1.3
    return orig,fresh


def run():
    n=0
    def passed(name):
        nonlocal n;n+=1;print('HF6_UNIT_PASS '+str(n)+' '+name,flush=True)
    ids=[f'S{i}' for i in range(1,16)]
    labels=np.array(ids,dtype=str)
    values=np.arange(1,16,dtype=float)
    chosen=np.ones(15,dtype=bool)
    draws=np.random.default_rng(20261120).integers(0,15,size=(2000,15),dtype=np.int16)
    result=bootstrap_p90_idmap(values,labels,chosen,ids,draws)
    brute=np.sort(values[draws],axis=1)[:,13]
    assert np.array_equal(result,brute)
    passed('S1_S15_ID_MAP_PRESERVES_NUMERIC_DRAW_ORDER')
    assert np.array_equal(result,np.asarray([sorted(values[row].tolist())[13] for row in draws]))
    passed('KNOWN_PLANTED_P90_DRAWS_EXACT')
    assert abs(result.mean()-brute.mean())<1e-12
    passed('PLANTED_P90_BOOTSTRAP_MEAN_WITHIN_TOLERANCE')
    expect_failure(lambda: bootstrap_p90_idmap(values,np.array(ids[:14]+['S99']),chosen,ids,draws),'BOOTSTRAP_UNKNOWN_SUBJECT:S99')
    passed('UNKNOWN_SUBJECT_REJECTED')
    expect_failure(lambda: check_bootstrap_guard(10.,[1.,np.nan],'injected_S99'),'HF6_BOOTSTRAP_NAN_WITH_FINITE_POINT')
    passed('FINITE_POINT_NAN_GUARD_TRIGGERS')
    check_bootstrap_guard(10.,[1.,2.],'finite')
    passed('FINITE_DRAWS_ACCEPTED')
    expect_failure(lambda:bootstrap_p90_idmap(values,labels,chosen,ids[:-1],draws),'HF6_BOOTSTRAP_DRAW_MATRIX_INVALID')
    passed('DRAW_SHAPE_AND_ID_COUNT_LOCKED')
    orig,new=synthetic_grid()
    out,ledger=compare_and_patch_grid(orig,new,'grid_81.csv','f'*64)
    assert len(out)==9720 and len(ledger)==4860
    assert all(x['original_sha256']=='f'*64 for x in ledger)
    passed('E2_SOURCE_COHORT_TOTAL_CI_ONLY_PATCHED')
    changed=new.copy(deep=True)
    changed.at[0,'value']='2'
    expect_failure(lambda:compare_and_patch_grid(orig,changed,'grid_81.csv','f'*64),'HF6_PROTECTED_IDENTITY_FAIL')
    passed('IDENTITY_CHECK_FAILS_PROTECTED_POINT_PERTURBATION')
    changed=new.copy(deep=True)
    changed.at[1,'ci_low']=0.7  # row 1: E1 source, protected CI
    expect_failure(lambda:compare_and_patch_grid(orig,changed,'grid_81.csv','f'*64),'HF6_PROTECTED_IDENTITY_FAIL')
    passed('IDENTITY_CHECK_FAILS_PROTECTED_CI_PERTURBATION')
    flags=[]
    for arm,method,endpoint,quantity in itertools.product(('WELCH','CNN'),
            ('NONE','ACC','PPG_SQI','COMBINED','MOSCATO_ADAPT'),('E1','E2'),('delta_cohort','delta_device')):
        flags.append(dict(arm=arm,method=method,endpoint=endpoint,quantity=quantity,
                          ci_excludes_zero_all_81='NOT_AVAILABLE' if endpoint=='E2' and quantity=='delta_cohort' else 'YES',
                          practical_threshold_all_81='NOT_AVAILABLE' if endpoint=='E2' and quantity=='delta_cohort' else 'YES',
                          point_min='1',point_max='1',unit='bpm' if endpoint=='E2' else 'pp'))
    origflags=pd.DataFrame(flags)
    fixed,changes=patch_flags(origflags,out,lambda values,low,high,threshold: ('YES','NO'),'e'*64)
    assert len(fixed)==40 and len(changes)==20
    assert all(fixed.loc[(fixed.endpoint=='E2')&(fixed.quantity=='delta_cohort'),'ci_excludes_zero_all_81']=='YES')
    passed('C5_ONLY_AFFECTED_FLAGS_UPDATED')
    expect_failure(lambda:bootstrap_p90_idmap(values,labels,chosen,ids,np.full((2000,15),15)),'HF6_BOOTSTRAP_DRAW_MATRIX_INVALID')
    passed('OUT_OF_RANGE_DRAW_INDEX_REJECTED')
    print(f'T04_HF6_SYNTHETIC_TEST_PASS count={n}',flush=True)

if __name__=='__main__':run()
