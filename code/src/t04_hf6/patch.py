"""T04-HF6: derived-only bootstrap subject-index adapter and immutable-output QA.

No source signals, model inference, fitting, or previous-output writes are permitted.
"""
from __future__ import annotations
import hashlib
import pathlib
import re
import numpy as np
import pandas as pd

NA = 'NOT_AVAILABLE'
CHANGED = {'S', 'delta_cohort', 'delta_total'}
KEY = ['scope', 'delta_e4_s', 'delta_gw5_s', 'arm', 'method', 'endpoint', 'quantity']


def bootstrap_p90_idmap(errors, subjects, selected, ids, draws):
    """Original T04 weighted-bootstrap P90 algorithm; fixes only the subject index.

    Draw values always index the original numerical ID order. Never sort `ids`.
    """
    v = np.asarray(errors, float)
    s = np.asarray(subjects, dtype=str)
    keep = np.asarray(selected, bool) & np.isfinite(v)
    ids = np.asarray(ids, dtype=str)
    draws = np.asarray(draws)
    if ids.ndim != 1 or not len(ids) or len(set(ids.tolist())) != len(ids):
        raise RuntimeError('HF6_BOOTSTRAP_ID_LIST_INVALID')
    if draws.ndim != 2 or draws.shape[1] != len(ids) or np.any(draws < 0) or np.any(draws >= len(ids)):
        raise RuntimeError('HF6_BOOTSTRAP_DRAW_MATRIX_INVALID')
    s = s[keep]
    v = v[keep]
    if not len(v):
        return np.full(len(draws), np.nan)
    lookup = {subject_id: i for i, subject_id in enumerate(ids.tolist())}
    unknown = sorted(set(s.tolist()) - set(lookup))
    if unknown:
        raise RuntimeError('BOOTSTRAP_UNKNOWN_SUBJECT:' + ','.join(unknown))
    idx = np.fromiter((lookup[label] for label in s), dtype=np.int32, count=len(s))
    order = np.argsort(v, kind='stable')
    v = v[order]
    idx = idx[order]
    n, k = len(v), len(ids)
    denom = np.bincount(idx, minlength=k).astype(float)
    prefix = np.empty((k, n), dtype=np.int32)
    for j in range(k):
        prefix[j] = np.cumsum(idx == j, dtype=np.int32)
    counts = np.zeros((len(draws), k), dtype=np.int32)
    for j in range(k):
        counts[:, j] = (draws == j).sum(axis=1)
    weights = np.divide(counts, denom[None, :], out=np.zeros((len(draws), k), float),
                        where=denom[None, :] > 0)
    mass = (counts * (denom[None, :] > 0)).sum(axis=1).astype(float)
    low = np.zeros(len(draws), dtype=np.int32)
    high = np.full(len(draws), n-1, dtype=np.int32)
    while np.any(low < high):
        mid = (low + high) // 2
        cum = np.sum(weights * prefix[:, mid].T, axis=1)
        cond = (cum >= .9 * mass) & (mass > 0)
        high = np.where(cond, mid, high)
        low = np.where(cond, low, mid + 1)
    return np.where(mass > 0, v[low], np.nan)


def check_bootstrap_guard(estimate, distribution, context):
    """Fail hard, not silently treat a finite-estimate NaN bootstrap as missing."""
    if np.isfinite(float(estimate)) and not np.isfinite(np.asarray(distribution, float)).all():
        raise RuntimeError('HF6_BOOTSTRAP_NAN_WITH_FINITE_POINT:' + str(context))


def numeric_or_none(value):
    try:
        v = float(value)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def compare_value(original, reproduced, context, tol=1e-9):
    a, b = numeric_or_none(original), numeric_or_none(reproduced)
    if a is None or b is None:
        if a is not None or b is not None:
            raise RuntimeError('HF6_PROTECTED_IDENTITY_FAIL:' + context + f' {original}!={reproduced}')
        return
    if abs(a-b) > tol:
        raise RuntimeError('HF6_PROTECTED_IDENTITY_FAIL:' + context + f' diff={abs(a-b)}')


def compare_and_patch_grid(original: pd.DataFrame, generated: pd.DataFrame, file_name, original_hash):
    """Protect every value and all previously defined CIs; patch only three E2 CI pairs."""
    if len(original) != 9720 or len(generated) != 9720:
        raise RuntimeError('HF6_GRID_ROW_COUNT_MISMATCH:' + file_name)
    if original[KEY].astype(str).duplicated().any() or generated[KEY].astype(str).duplicated().any():
        raise RuntimeError('HF6_GRID_DUPLICATE_KEY:' + file_name)
    new = generated.copy()
    # Exact data row alignment is essential. The frozen pipeline generates these rows in this order.
    for col in KEY:
        if not np.array_equal(original[col].astype(str).to_numpy(), new[col].astype(str).to_numpy()):
            raise RuntimeError('HF6_GRID_KEY_OR_ORDER_MISMATCH:' + file_name + ':' + col)
    output = original.copy(deep=True)
    ledger = []
    affected = (original['endpoint'].astype(str).eq('E2') &
                original['quantity'].astype(str).isin(CHANGED))
    if int(affected.sum()) != 2430:
        raise RuntimeError('HF6_E2_AFFECTED_ROW_COUNT:' + file_name)
    protected_cols = [c for c in original.columns if c not in ('ci_low','ci_high')]
    for i in range(len(original)):
        context = f'{file_name}:row{i}'
        for col in protected_cols:
            if col in ('value',):
                compare_value(original.iloc[i][col], new.iloc[i][col], context+':'+col)
            elif str(original.iloc[i][col]) != str(new.iloc[i][col]):
                # Integer and categorical metadata must be strictly unchanged.
                raise RuntimeError('HF6_PROTECTED_FIELD_MISMATCH:' + context + ':' + col)
        for field in ('ci_low','ci_high'):
            old = str(original.iloc[i][field])
            candidate = new.iloc[i][field]
            if not bool(affected.iloc[i]):
                compare_value(old, candidate, context+':'+field)
                continue
            point = numeric_or_none(original.iloc[i]['value'])
            candidate_num = numeric_or_none(candidate)
            if point is not None and candidate_num is None:
                raise RuntimeError('HF6_BOOTSTRAP_NAN_WITH_FINITE_POINT:' + context+':'+field)
            if point is None:
                result = 'NOT_AVAILABLE; E2_POINT_ESTIMATE_UNDEFINED'
            else:
                result = '%.12g' % candidate_num
            output.at[i,field] = result
            if old != result:
                ledger.append(dict(file=file_name, field=field, row_key='|'.join(map(str,original.loc[i,KEY].tolist())),
                                   old_value_or_label=old, new_value=result, original_sha256=original_hash))
    # Exact preservation of protected cells, including original decimal formatting.
    for col in protected_cols:
        if not original[col].astype(str).equals(output[col].astype(str)):
            raise RuntimeError('HF6_PROTECTED_OUTPUT_CHANGED:' + file_name + ':' + col)
    if not output.loc[~affected,['ci_low','ci_high']].astype(str).equals(original.loc[~affected,['ci_low','ci_high']].astype(str)):
        raise RuntimeError('HF6_PROTECTED_CI_CHANGED:' + file_name)
    return output, ledger


def patch_flags(original: pd.DataFrame, grid: pd.DataFrame, check_flags, original_hash):
    if len(original)!=40:
        raise RuntimeError('HF6_FLAGS_ROW_COUNT_INVALID')
    out=original.copy(deep=True);ledger=[]
    mask=(out['endpoint'].astype(str)=='E2')&(out['quantity'].astype(str)=='delta_cohort')
    if int(mask.sum())!=10:
        raise RuntimeError('HF6_C5_AFFECTED_COUNT_INVALID')
    for i in out.index[mask]:
        row=out.loc[i]
        q=grid[(grid.arm==row.arm)&(grid.method==row.method)&(grid.endpoint=='E2')&
               (grid.quantity=='delta_cohort')]
        if len(q)!=81:raise RuntimeError('HF6_C5_GRID_ROWS_INVALID')
        values=pd.to_numeric(q.value,errors='coerce').to_numpy(float)
        lo=pd.to_numeric(q.ci_low,errors='coerce').to_numpy(float)
        hi=pd.to_numeric(q.ci_high,errors='coerce').to_numpy(float)
        flags=check_flags(values,lo,hi,2.)
        for key,v in zip(('ci_excludes_zero_all_81','practical_threshold_all_81'),flags):
            old=str(out.loc[i,key]);out.at[i,key]=v
            if old!=v:
                ledger.append(dict(file='secondary_decision_flags.csv',field=key,
                                   row_key='|'.join(str(row[k]) for k in ('arm','method','endpoint','quantity')),
                                   old_value_or_label=old,new_value=v,original_sha256=original_hash))
    for col in original.columns:
        if col not in ('ci_excludes_zero_all_81','practical_threshold_all_81'):
            if not original[col].astype(str).equals(out[col].astype(str)):
                raise RuntimeError('HF6_FLAG_PROTECTED_FIELD_CHANGED:'+col)
    for i in out.index[~mask]:
        if out.loc[i].astype(str).tolist()!=original.loc[i].astype(str).tolist():
            raise RuntimeError('HF6_FLAG_UNAFFECTED_ROW_CHANGED')
    return out,ledger


def sha(path):
    h=hashlib.sha256()
    with pathlib.Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def csv_encode(df):
    return df.to_csv(index=False,lineterminator='\n').encode('utf-8')
