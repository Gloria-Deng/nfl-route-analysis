"""Read-only diagnostics for the existing r8 design; no pipeline or data loading.

Call diagnose_existing_cell(cell, prefilter_sub, finite_mask, NUM, CAT, design).
The supplied prefilter_sub MUST be parent.iloc[original_rows], not cell.sub.
No levels, scales, columns, estimates, SEs or bootstrap methods are changed.
"""
import numpy as np
import pandas as pd


def matrix_diagnostics(x, y, context):
    x, y, c = np.asarray(x, float), np.asarray(y, float), np.asarray(context, float)
    if x.ndim != 1 or y.shape != x.shape or c.ndim != 2 or len(c) != len(x) or not len(x):
        raise ValueError("nonempty aligned x/y/context required")
    if not all(np.isfinite(a).all() for a in (x, y, c)):
        raise ValueError("finite inputs required")
    full = np.column_stack([x, c])
    rc = int(np.linalg.matrix_rank(c)) if c.shape[1] else 0
    rf = int(np.linalg.matrix_rank(full))
    rx = x - c @ np.linalg.lstsq(c, x, rcond=None)[0]
    ry = y - c @ np.linalg.lstsq(c, y, rcond=None)[0]
    residual_norm = float(np.linalg.norm(rx))
    tol = float(np.finfo(float).eps * max(full.shape) * np.linalg.norm(full, 2))
    identified = rf > rc and residual_norm > tol
    joint = float(np.linalg.lstsq(full, y, rcond=None)[0][0])
    slope = float(rx @ ry / (rx @ rx)) if identified else None
    q = np.linalg.qr(c)[0]
    lx, ly = x - q @ (q.T @ x), y - q @ (q.T @ y)
    legacy = float(lx @ ly / (lx @ lx)) if np.linalg.norm(lx) > tol else None
    def condition(a):
        if not a.shape[1]:
            return None
        v = float(np.linalg.cond(a))
        return v if np.isfinite(v) else "infinite"
    return dict(n_rows=len(x), control_columns=c.shape[1], control_rank=rc,
        full_columns=full.shape[1], full_rank=rf,
        nominal_residual_df=len(x)-full.shape[1], rank_residual_df=len(x)-rf,
        control_condition=condition(c), full_condition=condition(full),
        predictor_identifiable=bool(identified), residual_x_norm=residual_norm,
        identification_tolerance=tol,
        joint_lstsq_coefficient=joint, rank_aware_fwl_slope=slope,
        slope_parity=bool(np.isclose(slope, joint, atol=1e-10, rtol=1e-8)) if identified else None,
        legacy_qr_slope=legacy,
        legacy_qr_minus_joint=(legacy-joint) if identified and legacy is not None else None,
        cluster_se_review_required=rf < full.shape[1])


def diagnose_existing_cell(cell, prefilter_sub, retained_mask, numeric, categorical, design_fn):
    d = prefilter_sub
    mask = np.asarray(retained_mask)
    if mask.dtype != bool or mask.shape != (len(d),) or int(mask.sum()) != len(cell.x):
        raise ValueError("explicit original finite-row boolean mask required")
    parts = [np.ones((len(d), 1))]
    factors, nums = {}, {}
    for name in numeric:
        if name not in d.columns:
            nums[name] = {"status": "absent"}
            continue
        v = pd.to_numeric(d[name], errors="coerce")
        v = v.fillna(v.median())
        retained = bool(v.std() > 0)
        nums[name] = {"emitted": retained, "selection_before_finite_filter": True}
        if retained:
            parts.append(((v-v.mean()) / v.std()).values[:, None])
    for name in categorical:
        if name not in d.columns:
            factors[name] = {"status": "absent"}
            continue
        s = d[name].astype("object").where(d[name].notna(), "MISSING")
        counts = s.value_counts()
        vc = s.value_counts(normalize=True)
        eligible = bool(d[name].notna().mean()*100 >= 20)
        retained = [v for v in vc.index if vc[v]*100 >= 20] if eligible else []
        emitted = retained[1:]
        reference = retained[0] if retained else None
        pooled = [v for v in vc.index if v not in emitted]
        factors[name] = dict(eligible=eligible, retained_levels=[repr(v) for v in retained],
            reference_level=repr(reference) if retained else None,
            emitted_levels=[repr(v) for v in emitted],
            pooled_reference_levels=[repr(v) for v in pooled],
            rows_before={repr(k): int(v) for k,v in counts.items()},
            rows_after={repr(k): int(v) for k,v in s.iloc[np.flatnonzero(mask)].value_counts().items()},
            emitted_columns=len(emitted))
        for v in emitted:
            parts.append((s == v).values.astype(float)[:, None])
    reconstructed = np.column_stack(parts)
    actual = np.asarray(design_fn(d), float)
    if reconstructed.shape != actual.shape or not np.allclose(reconstructed, actual, equal_nan=True):
        raise ValueError("audit metadata does not reproduce supplied design")
    if actual[mask].shape != cell.Xc.shape or not np.allclose(actual[mask], cell.Xc, equal_nan=True):
        raise ValueError("prefilter frame/mask does not reproduce Cell.Xc")
    out = matrix_diagnostics(cell.x, cell.y, cell.Xc)
    out.update(n_prefilter_rows=len(d), factors=factors, numeric=nums,
        design_reproduction_passed=True, selection_before_finite_filter=True,
        inferential_validation_performed=False)
    return out
