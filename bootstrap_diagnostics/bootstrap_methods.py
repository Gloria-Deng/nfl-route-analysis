"""Small synthetic-method comparison utilities, not deployed competition code."""
import numpy as np


def validate(x, y, context, group_ids, weights):
    x, y, context = np.asarray(x, float), np.asarray(y, float), np.asarray(context, float)
    ids, weights = np.asarray(group_ids, int), np.asarray(weights, float)
    if x.ndim != 1 or y.shape != x.shape or ids.shape != x.shape:
        raise ValueError("x, y and group_ids must be aligned one-dimensional arrays")
    if context.ndim != 2 or context.shape[0] != len(x):
        raise ValueError("context rows must align")
    if weights.ndim != 2 or np.any(ids < 0) or np.any(ids >= weights.shape[1]):
        raise ValueError("weights must have one column per group")
    if any(not np.isfinite(a).all() for a in (x, y, context, weights)) or np.any(weights < 0):
        raise ValueError("Inputs must be finite and weights nonnegative")
    return x, y, context, ids, weights


def fixed_residual_draws(x, y, context, group_ids, weights):
    """Replicate the current code's unpivoted-QR, fixed-residual weighted ratios."""
    x, y, context, ids, weights = validate(x, y, context, group_ids, weights)
    q = np.linalg.qr(context)[0]
    xr, yr = x - q @ (q.T @ x), y - q @ (q.T @ y)
    a = np.bincount(ids, weights=xr * yr, minlength=weights.shape[1])
    c = np.bincount(ids, weights=xr * xr, minlength=weights.shape[1])
    numerator, denominator = weights @ a, weights @ c
    out = np.full(len(weights), np.nan)
    np.divide(numerator, denominator, out=out, where=denominator > 1e-12)
    return out


def full_refit_draws(x, y, context, group_ids, weights):
    """Cluster pairs bootstrap, refitting all coefficients in fixed original units.

    Context columns and initial variable transformations are held fixed explicitly.
    Resamples where the focal coefficient is unidentified are NaN, not valid draws.
    """
    x, y, context, ids, weights = validate(x, y, context, group_ids, weights)
    design = np.column_stack([x, context])
    out = np.full(len(weights), np.nan)
    for i, w in enumerate(weights):
        root = np.sqrt(w[ids])
        xx, cc = design * root[:, None], context * root[:, None]
        if np.linalg.matrix_rank(xx) <= np.linalg.matrix_rank(cc):
            continue
        out[i] = np.linalg.lstsq(xx, y * root, rcond=None)[0][0]
    return out


def weighted_fwl_draws(x, y, context, group_ids, weights):
    """Correct FWL comparison: re-estimate the nuisance projections for EACH draw."""
    x, y, context, ids, weights = validate(x, y, context, group_ids, weights)
    out = np.full(len(weights), np.nan)
    for i, w in enumerate(weights):
        row_w = w[ids]
        root = np.sqrt(row_w)
        cc = context * root[:, None]
        if np.linalg.matrix_rank(np.column_stack([x * root, cc])) <= np.linalg.matrix_rank(cc):
            continue
        xr = x - context @ np.linalg.lstsq(cc, x * root, rcond=None)[0]
        yr = y - context @ np.linalg.lstsq(cc, y * root, rcond=None)[0]
        denominator = np.sum(row_w * xr * xr)
        if denominator > 1e-12:
            out[i] = np.sum(row_w * xr * yr) / denominator
    return out
