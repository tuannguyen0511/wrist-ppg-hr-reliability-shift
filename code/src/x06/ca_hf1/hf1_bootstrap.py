"""EXPLORATORY_POST_G3: partition draws, never alter the frozen HF6 function."""
import numpy as np


def zero_mass_mask(error, subject, selected, ids, draws):
    """A draw is empty iff no drawn ID has a selected finite-error window."""
    v = np.asarray(error, float)
    s = np.asarray(subject, dtype=str)
    sel = np.asarray(selected, bool)
    d = np.asarray(draws)
    ids = list(ids)
    if v.ndim != 1 or s.shape != v.shape or sel.shape != v.shape:
        raise ValueError('HF1_INPUT_SHAPE')
    if not ids or len(set(ids)) != len(ids) or not set(s).issubset(ids):
        raise ValueError('HF1_SUBJECT_IDS')
    if d.ndim != 2 or d.shape[1] != len(ids) or not np.issubdtype(d.dtype, np.integer) or np.any(d < 0) or np.any(d >= len(ids)):
        raise ValueError('HF1_DRAW_SCHEMA')
    active_ids = set(s[sel & np.isfinite(v)])
    active = np.asarray([sid in active_ids for sid in ids], bool)
    return ~active[d].any(axis=1)


def partitioned_idmap(fn, error, subject, selected, ids, draws):
    """Call the supplied frozen function once per nonempty group; scatter unchanged results."""
    zero = zero_mass_mask(error, subject, selected, ids, draws)
    d = np.asarray(draws)
    out = np.empty(len(d), dtype=float)
    for group in (~zero, zero):
        if group.any():
            values = np.asarray(fn(error, subject, selected, ids, d[group]), float)
            if values.shape != (int(group.sum()),):
                raise ValueError('HF1_BOOT_SHAPE')
            out[group] = values
    if not np.isfinite(out[~zero]).all() or not np.isnan(out[zero]).all():
        raise ValueError('HF1_BOOT_MASS_RESULT_MISMATCH')
    return out, zero
