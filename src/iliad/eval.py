"""Evaluate training-set predictions using the shared spatial CV folds."""

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import r2_score, roc_auc_score

from iliad.models.baseline import CellTypeBaseline


def _metrics(observed, predicted, raw_observed=None):
    r2 = float(r2_score(observed, predicted, force_finite=False))
    if np.ptp(observed) == 0 or np.ptp(predicted) == 0:
        pearson = spearman = float("nan")
    else:
        pearson = float(pearsonr(observed, predicted).statistic)
        spearman = float(spearmanr(observed, predicted).statistic)
    result = {"r2": r2, "pearson": pearson, "spearman": spearman}
    if raw_observed is not None:
        detected = (np.asarray(raw_observed) > 0).astype(int)
        if np.ptp(detected) > 0 and np.ptp(predicted) > 0:
            result["detection_auroc"] = float(roc_auc_score(detected, predicted))
        else:
            result["detection_auroc"] = float("nan")
    return result


def evaluate_baseline_cv(
    spot_ids, features, feature_names, targets, target_names, folds, *, raw_targets=None
):
    """Fit a new B0 per fold and return per-fold, fold_mean, fold_sd, and pooled OOF metrics."""
    spot_ids = list(spot_ids)
    x = np.asarray(features, dtype=float)
    y = np.asarray(targets, dtype=float)
    raw_y = None if raw_targets is None else np.asarray(raw_targets, dtype=float)
    if len(spot_ids) != len(set(spot_ids)):
        raise ValueError("Duplicate spot IDs")
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != len(spot_ids) or y.shape[0] != len(spot_ids):
        raise ValueError("Feature and target matrices must have one row per spot")
    if raw_y is not None and raw_y.shape != y.shape:
        raise ValueError("raw_targets must match targets shape")
    if y.shape[1] != len(target_names) or len(set(target_names)) != len(target_names):
        raise ValueError("Target names must be unique and match target columns")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Features and targets must be finite")
    if any(len(fold["validation"]) < 2 for fold in folds):
        raise ValueError("Each validation fold must contain at least two spots")

    index = {spot: i for i, spot in enumerate(spot_ids)}
    predictions = np.full(y.shape, np.nan)
    fold_by_spot = np.full(len(spot_ids), -1, dtype=int)
    fold_metrics = []
    for fold in folds:
        train_ids = fold["train"]
        valid_ids = fold["validation"]
        if len(set(train_ids)) != len(train_ids) or len(set(valid_ids)) != len(valid_ids):
            raise ValueError("Repeated IDs in fold")
        if set(train_ids) & set(valid_ids):
            raise ValueError("Training and validation overlap")
        if not set(train_ids + valid_ids).issubset(index):
            raise ValueError("Fold contains unknown spot IDs")
        train = np.array([index[spot] for spot in train_ids], dtype=int)
        valid = np.array([index[spot] for spot in valid_ids], dtype=int)
        if (fold_by_spot[valid] != -1).any():
            raise ValueError("A spot appears in more than one validation fold")
        model = CellTypeBaseline().fit(
            x[train], y[train], feature_names=feature_names, target_names=target_names
        )
        predicted = model.predict(x[valid], feature_names=feature_names)
        predictions[valid] = predicted
        fold_by_spot[valid] = fold["fold"]
        for col, target in enumerate(target_names):
            raw_col = None if raw_y is None else raw_y[valid, col]
            fold_metrics.append({
                "scope": "fold", "fold": fold["fold"], "target": target,
                "n_train": len(train), "n_validation": len(valid),
                **_metrics(y[valid, col], predicted[:, col], raw_observed=raw_col),
            })
    if (fold_by_spot == -1).any() or not np.isfinite(predictions).all():
        raise ValueError("Validation predictions do not cover every spot")

    metrics = list(fold_metrics)
    metric_keys = ["r2", "pearson", "spearman"] + (["detection_auroc"] if raw_y is not None else [])
    for target in target_names:
        rows = [row for row in fold_metrics if row["target"] == target]
        mean_row = {"scope": "fold_mean", "fold": "", "target": target, "n_train": "", "n_validation": len(spot_ids)}
        sd_row = {"scope": "fold_sd", "fold": "", "target": target, "n_train": "", "n_validation": len(spot_ids)}
        for key in metric_keys:
            vals = np.array([row[key] for row in rows], dtype=float)
            valid_vals = vals[np.isfinite(vals)]
            mean_row[key] = float(np.mean(valid_vals)) if len(valid_vals) else float("nan")
            sd_row[key] = float(np.std(valid_vals, ddof=1)) if len(valid_vals) > 1 else float("nan")
        metrics.append(mean_row)
        metrics.append(sd_row)

    for col, target in enumerate(target_names):
        raw_col = None if raw_y is None else raw_y[:, col]
        metrics.append({
            "scope": "pooled_oof", "fold": "", "target": target,
            "n_train": "", "n_validation": len(spot_ids),
            **_metrics(y[:, col], predictions[:, col], raw_observed=raw_col),
        })
    return metrics, predictions, fold_by_spot


def compute_spatial_inner_groups(
    coordinates_um: np.ndarray, *, block_size_um: float = 300.0
) -> np.ndarray:
    """Assign each spot a 2D spatial tile ID for spatially grouped inner CV."""
    coords = np.asarray(coordinates_um, dtype=float)
    bx = np.floor((coords[:, 0] - coords[:, 0].min()) / block_size_um).astype(int)
    by = np.floor((coords[:, 1] - coords[:, 1].min()) / block_size_um).astype(int)
    max_y = int(by.max()) + 1 if len(by) else 1
    return bx * max_y + by


def evaluate_multimodal_cv(
    model_factory,
    spot_ids,
    cell_types,
    cell_type_names,
    rna_log1p,
    gene_names,
    targets,
    target_names,
    folds,
    *,
    coordinates_um=None,
    inner_block_size_um: float = 300.0,
    raw_targets=None,
):
    """Evaluate a cell-type + RNA model across shared spatial CV folds with zero leakage.

    Fits a fresh model instance per fold strictly on training spots, using
    spatially grouped inner CV when coordinates_um is supplied.
    """
    spot_ids = list(spot_ids)
    ct = np.asarray(cell_types, dtype=float)
    rna = np.asarray(rna_log1p, dtype=float)
    y = np.asarray(targets, dtype=float)
    raw_y = None if raw_targets is None else np.asarray(raw_targets, dtype=float)
    inner_groups_all = (
        None
        if coordinates_um is None
        else compute_spatial_inner_groups(coordinates_um, block_size_um=inner_block_size_um)
    )

    index = {spot: i for i, spot in enumerate(spot_ids)}
    predictions = np.full(y.shape, np.nan)
    fold_by_spot = np.full(len(spot_ids), -1, dtype=int)
    fold_metrics = []
    fitted_models = []

    for fold in folds:
        train = np.array([index[spot] for spot in fold["train"]], dtype=int)
        valid = np.array([index[spot] for spot in fold["validation"]], dtype=int)
        if set(train.tolist()) & set(valid.tolist()):
            raise ValueError("Training and validation overlap")
        if (fold_by_spot[valid] != -1).any():
            raise ValueError("A spot appears in more than one validation fold")
        model = model_factory()
        groups_train = None if inner_groups_all is None else inner_groups_all[train]
        model.fit(
            ct[train],
            rna[train],
            y[train],
            cell_type_names=cell_type_names,
            gene_names=gene_names,
            target_names=target_names,
            inner_groups=groups_train,
        )
        predicted = model.predict(
            ct[valid],
            rna[valid],
            cell_type_names=cell_type_names,
            gene_names=gene_names,
        )
        predictions[valid] = predicted
        fold_by_spot[valid] = fold["fold"]
        fitted_models.append(model)
        for col, target in enumerate(target_names):
            raw_col = None if raw_y is None else raw_y[valid, col]
            fold_metrics.append({
                "scope": "fold", "fold": fold["fold"], "target": target,
                "n_train": len(train), "n_validation": len(valid),
                **_metrics(y[valid, col], predicted[:, col], raw_observed=raw_col),
            })

    if (fold_by_spot == -1).any() or not np.isfinite(predictions).all():
        raise ValueError("Validation predictions do not cover every spot")

    metrics = list(fold_metrics)
    metric_keys = ["r2", "pearson", "spearman"] + (["detection_auroc"] if raw_y is not None else [])
    for target in target_names:
        rows = [row for row in fold_metrics if row["target"] == target]
        mean_row = {"scope": "fold_mean", "fold": "", "target": target, "n_train": "", "n_validation": len(spot_ids)}
        sd_row = {"scope": "fold_sd", "fold": "", "target": target, "n_train": "", "n_validation": len(spot_ids)}
        for key in metric_keys:
            vals = np.array([row[key] for row in rows], dtype=float)
            valid_vals = vals[np.isfinite(vals)]
            mean_row[key] = float(np.mean(valid_vals)) if len(valid_vals) else float("nan")
            sd_row[key] = float(np.std(valid_vals, ddof=1)) if len(valid_vals) > 1 else float("nan")
        metrics.append(mean_row)
        metrics.append(sd_row)

    for col, target in enumerate(target_names):
        raw_col = None if raw_y is None else raw_y[:, col]
        metrics.append({
            "scope": "pooled_oof", "fold": "", "target": target,
            "n_train": "", "n_validation": len(spot_ids),
            **_metrics(y[:, col], predictions[:, col], raw_observed=raw_col),
        })
    return metrics, predictions, fold_by_spot, fitted_models


def block_bootstrap_ci(
    observed: np.ndarray,
    predicted: np.ndarray,
    block_ids: np.ndarray,
    *,
    baseline_predicted: np.ndarray | None = None,
    n_bootstrap: int = 2000,
    ci_level: float = 0.95,
    random_seed: int = 42,
) -> dict[str, float]:
    """Compute spatial block-bootstrap 95% CIs for R2, Pearson, Spearman (and paired deltas vs baseline)."""
    y = np.asarray(observed, dtype=float)
    yhat = np.asarray(predicted, dtype=float)
    blocks = np.asarray(block_ids)
    ybase = None if baseline_predicted is None else np.asarray(baseline_predicted, dtype=float)
    if y.ndim != 1 or yhat.shape != y.shape or blocks.shape != y.shape:
        raise ValueError("observed, predicted, and block_ids must be matching 1D arrays")
    if ybase is not None and ybase.shape != y.shape:
        raise ValueError("baseline_predicted must match observed shape")

    unique_blocks = np.unique(blocks)
    if len(unique_blocks) < 2:
        raise ValueError("At least two spatial blocks are required for block bootstrap")
    block_indices = [np.flatnonzero(blocks == b) for b in unique_blocks]
    n_blocks = len(block_indices)

    point = _metrics(y, yhat)
    base_point = _metrics(y, ybase) if ybase is not None else None

    rng = np.random.default_rng(random_seed)
    boot_m = {k: np.empty(n_bootstrap, dtype=float) for k in ("r2", "pearson", "spearman")}
    boot_d = (
        {k: np.empty(n_bootstrap, dtype=float) for k in ("r2", "pearson", "spearman")}
        if ybase is not None else None
    )

    for b in range(n_bootstrap):
        drawn = rng.integers(0, n_blocks, size=n_blocks)
        idx = np.concatenate([block_indices[i] for i in drawn])
        yb = y[idx]
        yp = yhat[idx]
        mb = _metrics(yb, yp)
        for k in boot_m:
            boot_m[k][b] = mb[k]
        if ybase is not None:
            m0 = _metrics(yb, ybase[idx])
            for k in boot_d:
                boot_d[k][b] = mb[k] - m0[k]

    alpha = (1.0 - ci_level) / 2.0
    lo_q, hi_q = alpha, 1.0 - alpha
    out: dict[str, float] = {"n_blocks": int(n_blocks), "n_bootstrap": int(n_bootstrap)}
    for k in ("r2", "pearson", "spearman"):
        vals = boot_m[k][np.isfinite(boot_m[k])]
        out[k] = float(point[k])
        out[f"{k}_ci_low"] = float(np.quantile(vals, lo_q)) if len(vals) else float("nan")
        out[f"{k}_ci_high"] = float(np.quantile(vals, hi_q)) if len(vals) else float("nan")
    if boot_d is not None and base_point is not None:
        for k in ("r2", "pearson", "spearman"):
            dvals = boot_d[k][np.isfinite(boot_d[k])]
            out[f"delta_{k}"] = float(point[k] - base_point[k])
            out[f"delta_{k}_ci_low"] = float(np.quantile(dvals, lo_q)) if len(dvals) else float("nan")
            out[f"delta_{k}_ci_high"] = float(np.quantile(dvals, hi_q)) if len(dvals) else float("nan")
            # One-sided bootstrap p-value testing H1: delta > 0
            out[f"delta_{k}_p_gt0"] = (
                float((1 + np.sum(dvals <= 0.0)) / (len(dvals) + 1)) if len(dvals) else float("nan")
            )
    return out
