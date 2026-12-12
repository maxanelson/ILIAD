"""Reference-based estimates of spot-level RNA mixture weights.

The reference must be independent of the spatial datasets and contain
nonnegative, linear-scale mean expression for each gene and cell type.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import re

import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls


EXCLUDED_TARGET_GENES = ("PDCD1LG2", "CD86", "VCAM1", "ICAM1", "FCER2")
SUPPORTED_METHODS = ("nnls", "varw_nnls", "poisson_mle", "nb_mle")

# Hyper-abundant ribosomal, mitochondrial, immunoglobulin, and housekeeping/lncRNA
# transcripts that exhibit large capture-ratio shifts across scRNA-seq, DBiT-seq,
# and Visium platforms and dominate unweighted count objectives.
TECHNICAL_GENE_PATTERN = re.compile(
    r"^(RP[SL]\d|RPLP\d|MT[-.]|IG[HKL][VDJC]|IGKC$|IGLC\d|IGHA\d|IGHG\d|"
    r"IGHM$|IGHD$|IGHE$|JCHAIN$|MALAT1$|NEAT1$|B2M$|EEF1A1$|ACTB$|ACTG1$|"
    r"TMSB4X$|TPT1$|FTL$|FTH1$)"
)


@dataclass(frozen=True)
class ReferenceSignature:
    """Fixed gene-by-cell-type reference and its feature-matching provenance.

    Profiles are normalized on the full clean shared reference before any
    optional marker subsetting (unless preserve_full_clean_scale is False), so
    fitted coefficients represent relative RNA-pool contributions rather than
    calibrated cell counts.
    """

    profiles: pd.DataFrame
    mappings: dict[str, pd.DataFrame]
    ambiguous_genes: pd.DataFrame
    excluded_reference_genes: tuple[str, ...]
    excluded_dataset_genes: dict[str, tuple[str, ...]]
    unmatched_reference_genes: tuple[str, ...]
    zero_reference_genes: tuple[str, ...]
    technical_genes_removed: tuple[str, ...] = ()
    marker_selection_mode: str = "all"


def _gene_groups(labels: Sequence[str], source: str) -> dict[str, list[str]]:
    """Group names by spelling with hyphens replaced by dots."""
    if isinstance(labels, str):
        raise ValueError(f"{source} gene labels must be a sequence of names")
    groups: dict[str, list[str]] = {}
    for label in labels:
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"{source} gene labels must be nonempty strings")
        key = label.replace("-", ".")
        groups.setdefault(key, []).append(label)
    return groups


def _shared_gene_groups(
    gene_sets: Mapping[str, Sequence[str]],
) -> tuple[dict[str, dict[str, list[str]]], set[str], pd.DataFrame]:
    if not gene_sets or any(
        not isinstance(name, str) or not name.strip() or name == "canonical_gene"
        for name in gene_sets
    ):
        raise ValueError("gene_sets must have nonempty dataset names other than 'canonical_gene'")
    groups = {name: _gene_groups(labels, name) for name, labels in gene_sets.items()}
    common = set.intersection(*(set(genes) for genes in groups.values()))
    ambiguous = []
    for dataset, genes in groups.items():
        for key, labels in genes.items():
            if len(labels) > 1:
                ambiguous.append(
                    {"dataset": dataset, "normalized_gene": key, "labels": tuple(labels)}
                )
    ambiguity = pd.DataFrame(ambiguous, columns=["dataset", "normalized_gene", "labels"])
    return groups, common, ambiguity


def match_shared_genes(
    gene_sets: Mapping[str, Sequence[str]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Map all unambiguous shared genes between datasets without inspecting values.

    Returns a table with one row per shared canonical gene and one original
    label column per dataset, plus a table recording all collisions. Gene order
    follows the first dataset. The only alias rule replaces hyphens with dots.
    """
    groups, common, ambiguity = _shared_gene_groups(gene_sets)
    ambiguous_keys = set(ambiguity["normalized_gene"])
    first = next(iter(groups.values()))
    shared = [key for key in first if key in common and key not in ambiguous_keys]
    mapping = pd.DataFrame(
        {
            "canonical_gene": shared,
            **{name: [genes[key][0] for key in shared] for name, genes in groups.items()},
        }
    )
    return mapping, ambiguity


def _match_table(reference_genes: Sequence[str], groups: dict[str, list[str]]) -> pd.DataFrame:
    rows = []
    for reference_gene in reference_genes:
        spatial_gene = groups[reference_gene.replace("-", ".")][0]
        rows.append(
            {
                "reference_gene": reference_gene,
                "spatial_gene": spatial_gene,
                "match": "exact" if reference_gene == spatial_gene else "hyphen_to_dot",
            }
        )
    return pd.DataFrame(rows, columns=["reference_gene", "spatial_gene", "match"])


def select_reference_markers(
    profiles_norm: pd.DataFrame,
    *,
    max_genes: int = 1500,
    min_expression: float = 2e-5,
    min_fold_change_vs_median: float = 3.0,
) -> list[str]:
    """Select lineage-informative genes strictly from the independent reference.

    Ranks genes by fold-change of the maximum cell-type expression over the
    across-cell-type median, weighted by log expression. Using the median rather
    than the second-highest cell type preserves pan-lineage markers shared by
    sibling populations (e.g. CD3E across CD4/CD8 T cells, MS4A1 across B cells).
    """
    if max_genes < profiles_norm.shape[1]:
        raise ValueError("max_genes must be at least the number of reference cell types")
    if min_expression < 0 or min_fold_change_vs_median < 1:
        raise ValueError("min_expression must be >= 0 and min_fold_change_vs_median >= 1")

    values = profiles_norm.to_numpy(dtype=float)
    row_max = values.max(axis=1)
    row_median = np.median(values, axis=1)
    eps = 1e-7
    fc_median = (row_max + eps) / (row_median + eps)
    mask = (row_max >= min_expression) & (fc_median >= min_fold_change_vs_median)
    indices = np.flatnonzero(mask)
    if len(indices) < profiles_norm.shape[1]:
        raise ValueError("Reference marker thresholds retained fewer genes than cell types")

    scores = np.log2(fc_median[indices]) * np.log1p(row_max[indices] * 1e5)
    ranked = indices[np.argsort(scores, kind="mergesort")[::-1][:max_genes]]
    # Preserve reference gene ordering for reproducibility.
    selected_idx = np.sort(ranked)
    return profiles_norm.index[selected_idx].tolist()


def prepare_reference(
    reference: pd.DataFrame,
    gene_sets: Mapping[str, Sequence[str]],
    *,
    exclude_genes: Sequence[str] = (),
    exclude_technical_genes: bool = False,
    marker_selection: Mapping[str, object] | None = None,
    preserve_full_clean_scale: bool = True,
) -> ReferenceSignature:
    """Fix one signature using an independent reference and dataset gene labels only.

    The reference has genes in rows and cell types in columns. gene_sets
    maps dataset or section names to their gene labels. Features that collide
    under hyphen-to-dot matching in any input are excluded and reported.
    Optional excluded genes support target-gene exclusion/ablation. Optional
    technical-gene filtering and reference-only marker selection prevent
    hyper-abundant housekeeping/IG/ribosomal transcripts from dominating fits.
    """
    if not isinstance(reference, pd.DataFrame) or reference.empty:
        raise ValueError("reference must be a nonempty gene-by-cell-type DataFrame")
    if not reference.index.is_unique:
        raise ValueError("reference gene names must be unique")
    if not reference.columns.is_unique or any(
        not isinstance(name, str) or not name.strip() for name in reference.columns
    ):
        raise ValueError("reference cell-type names must be unique nonempty strings")
    if not gene_sets or "reference" in gene_sets:
        raise ValueError("gene_sets must be nonempty and cannot use 'reference' as a name")
    try:
        values = reference.to_numpy(dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("reference values must be numeric") from error
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("reference values must be finite and nonnegative")

    excluded = set(_gene_groups(exclude_genes, "Excluded"))
    groups, common, ambiguity = _shared_gene_groups({"reference": reference.index, **gene_sets})
    ambiguous_keys = set(ambiguity["normalized_gene"])
    selected = common - ambiguous_keys - excluded
    reference_genes = [
        gene for gene in reference.index if gene.replace("-", ".") in selected
    ]
    if not reference_genes:
        raise ValueError("No unambiguous reference genes are shared across datasets")

    profiles = reference.loc[reference_genes].astype(float).copy()
    zero_genes = tuple(profiles.index[profiles.sum(axis=1) == 0])
    profiles = profiles.loc[profiles.sum(axis=1) > 0]

    technical_removed: tuple[str, ...] = ()
    if exclude_technical_genes:
        is_tech = [bool(TECHNICAL_GENE_PATTERN.match(gene.upper())) for gene in profiles.index]
        technical_removed = tuple(profiles.index[is_tech])
        profiles = profiles.loc[~np.asarray(is_tech, dtype=bool)]

    column_totals = profiles.sum(axis=0)
    if profiles.empty or (column_totals <= 0).any():
        raise ValueError("Every cell type needs positive reference signal in the shared genes")
    profiles = profiles.div(column_totals, axis=1)

    selection_mode = "all"
    if marker_selection is not None:
        selection_mode = str(marker_selection.get("mode", "all"))
        if selection_mode == "reference_markers":
            chosen = select_reference_markers(
                profiles,
                max_genes=int(marker_selection.get("max_genes", 1500)),
                min_expression=float(marker_selection.get("min_expression", 2e-5)),
                min_fold_change_vs_median=float(
                    marker_selection.get("min_fold_change_vs_median", 3.0)
                ),
            )
            profiles = profiles.loc[chosen].copy()
            if not preserve_full_clean_scale:
                sub_totals = profiles.sum(axis=0)
                if (sub_totals <= 0).any():
                    raise ValueError("Every cell type needs positive signal in selected markers")
                profiles = profiles.div(sub_totals, axis=1)
        elif selection_mode != "all":
            raise ValueError(f"Unsupported marker selection mode: {selection_mode}")

    if (profiles.sum(axis=0) <= 0).any():
        raise ValueError("Every cell type needs positive reference signal in the signature genes")
    if np.linalg.matrix_rank(profiles.to_numpy()) < len(profiles.columns):
        raise ValueError("Shared reference profiles are rank deficient across cell types")

    return ReferenceSignature(
        profiles=profiles,
        mappings={
            name: _match_table(profiles.index, genes)
            for name, genes in groups.items() if name != "reference"
        },
        ambiguous_genes=ambiguity,
        excluded_reference_genes=tuple(
            gene for gene in reference.index if gene.replace("-", ".") in excluded
        ),
        excluded_dataset_genes={
            name: tuple(label for key, labels in genes.items() if key in excluded for label in labels)
            for name, genes in groups.items() if name != "reference"
        },
        unmatched_reference_genes=tuple(
            gene for gene in reference.index
            if gene.replace("-", ".") not in common and gene.replace("-", ".") not in excluded
        ),
        zero_reference_genes=zero_genes,
        technical_genes_removed=technical_removed,
        marker_selection_mode=selection_mode,
    )


def match_reference_genes(
    signature: ReferenceSignature, spatial_gene_labels: Sequence[str]
) -> pd.DataFrame:
    """Return fixed signature-to-dataset mappings, rejecting missing or ambiguous genes."""
    groups = _gene_groups(spatial_gene_labels, "Spatial")
    missing = []
    ambiguous = []
    for gene in signature.profiles.index:
        matches = groups.get(gene.replace("-", "."), [])
        if not matches:
            missing.append(gene)
        elif len(matches) > 1:
            ambiguous.append(gene)
    if missing:
        examples = ", ".join(missing[:10])
        raise ValueError(f"Spatial data are missing {len(missing)} signature genes: {examples}")
    if ambiguous:
        examples = ", ".join(ambiguous[:10])
        raise ValueError(f"Spatial data have {len(ambiguous)} ambiguous signature genes: {examples}")
    return _match_table(signature.profiles.index, groups)


def _fit_nnls(profiles: np.ndarray, counts: np.ndarray, spot_index: pd.Index) -> np.ndarray:
    weights = np.empty((len(counts), profiles.shape[1]), dtype=float)
    for index, spot_counts in enumerate(counts):
        coefficients, _ = nnls(profiles, spot_counts)
        total = coefficients.sum()
        if total <= 0:
            raise ValueError(f"Spot {spot_index[index]!r} has no fitted reference signal")
        weights[index] = coefficients / total
    return weights


def _fit_varw_nnls(profiles: np.ndarray, counts: np.ndarray, spot_index: pd.Index) -> np.ndarray:
    gene_means = profiles.mean(axis=1)
    floor = float(np.percentile(gene_means, 10))
    scale = np.maximum(gene_means + floor, 1e-12)
    inv_scale = 1.0 / scale
    scaled_profiles = np.ascontiguousarray(profiles * inv_scale[:, None])
    weights = np.empty((len(counts), profiles.shape[1]), dtype=float)
    for index, spot_counts in enumerate(counts):
        coefficients, _ = nnls(scaled_profiles, spot_counts * inv_scale)
        total = coefficients.sum()
        if total <= 0:
            raise ValueError(f"Spot {spot_index[index]!r} has no fitted reference signal")
        weights[index] = coefficients / total
    return weights


def _fit_poisson_mle(
    profiles: np.ndarray, counts: np.ndarray, spot_index: pd.Index, *, max_iter: int = 200
) -> np.ndarray:
    """Estimate nonnegative mixture weights via additive Poisson MLE (EM updates)."""
    eps = 1e-12
    n_spots = counts.shape[0]
    n_types = profiles.shape[1]
    col_sums = profiles.sum(axis=0)[None, :]
    totals = counts.sum(axis=1, keepdims=True)
    beta = np.full((n_spots, n_types), 1.0 / n_types, dtype=float) * (totals / col_sums.mean())
    for _ in range(max_iter):
        mu = beta @ profiles.T + eps
        beta *= ((counts / mu) @ profiles) / col_sums
    row_totals = beta.sum(axis=1)
    if (row_totals <= 0).any() or not np.isfinite(row_totals).all():
        bad = int(np.flatnonzero(~np.isfinite(row_totals) | (row_totals <= 0))[0])
        raise ValueError(f"Spot {spot_index[bad]!r} has no fitted reference signal")
    return beta / row_totals[:, None]


def _fit_nb_mle(
    profiles: np.ndarray,
    counts: np.ndarray,
    spot_index: pd.Index,
    *,
    dispersion: float = 0.5,
    max_iter: int = 200,
) -> np.ndarray:
    """Estimate nonnegative mixture weights via additive Negative-Binomial MLE.

    Maximizes sum_g [y_g log(mu_g) - (y_g + r) log(mu_g + r)] subject to
    beta >= 0, where mu = P @ beta and r = 1 / dispersion (so Var(y_g) =
    mu_g + dispersion * mu_g^2). Uses fast Poisson EM warm-start followed by
    bound-constrained L-BFGS-B with exact analytical gradients.
    """
    if not np.isfinite(dispersion) or dispersion <= 0:
        raise ValueError("nb_dispersion must be positive and finite")
    eps = 1e-12
    inv_disp = 1.0 / float(dispersion)
    n_spots, _ = counts.shape
    n_types = profiles.shape[1]
    col_sums = profiles.sum(axis=0)[None, :]
    totals = counts.sum(axis=1, keepdims=True)
    # Warm-start at the Poisson MLE scale.
    beta_init = np.full((n_spots, n_types), 1.0 / n_types, dtype=float) * (totals / col_sums.mean())
    for _ in range(min(40, max_iter)):
        mu = beta_init @ profiles.T + eps
        beta_init *= ((counts / mu) @ profiles) / col_sums

    bounds = [(0.0, None)] * n_types
    weights = np.empty((n_spots, n_types), dtype=float)
    for index in range(n_spots):
        y = counts[index]

        def nll_and_grad(b):
            mu = profiles @ b + eps
            nll = float(np.sum((y + inv_disp) * np.log(mu + inv_disp) - y * np.log(mu)))
            grad_mu = (y + inv_disp) / (mu + inv_disp) - y / mu
            return nll, profiles.T @ grad_mu

        res = minimize(
            nll_and_grad,
            beta_init[index],
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": max_iter, "ftol": 1e-12},
        )
        coefficients = np.maximum(res.x, 0.0)
        total = coefficients.sum()
        if total <= 0 or not np.isfinite(total):
            raise ValueError(f"Spot {spot_index[index]!r} has no fitted reference signal")
        weights[index] = coefficients / total
    return weights


def apply_reference(
    signature: ReferenceSignature,
    spatial_counts: pd.DataFrame,
    *,
    method: str = "nnls",
    nb_dispersion: float = 0.5,
    max_iter: int = 200,
    zero_signal_policy: str = "error",
) -> pd.DataFrame:
    """Estimate normalized nonnegative RNA-mixture weights for each spot.

    spatial_counts has spots in rows and genes in columns. Coefficients
    are normalized to sum to one for each spot. These are relative RNA
    mixture weights in the selected gene pool, not calibrated cell fractions.
    """
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unsupported deconvolution method {method!r}; expected one of {SUPPORTED_METHODS}")
    if zero_signal_policy not in ("error", "uniform"):
        raise ValueError("zero_signal_policy must be 'error' or 'uniform'")
    if not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    if not isinstance(spatial_counts, pd.DataFrame) or spatial_counts.empty:
        raise ValueError("spatial_counts must be a nonempty spot-by-gene DataFrame")
    if not spatial_counts.index.is_unique or spatial_counts.index.hasnans:
        raise ValueError("spatial spot IDs must be unique and nonmissing")
    matches = match_reference_genes(signature, spatial_counts.columns)
    try:
        counts = spatial_counts.loc[:, matches["spatial_gene"]].to_numpy(dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("spatial counts must be numeric") from error
    if not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError("spatial counts must be finite and nonnegative")

    row_sums = counts.sum(axis=1)
    zero_mask = row_sums <= 0
    if zero_mask.any() and zero_signal_policy == "error":
        raise ValueError("Every spot needs positive RNA signal in the signature genes")

    profiles = np.ascontiguousarray(signature.profiles.to_numpy(dtype=float))
    n_types = profiles.shape[1]
    weights = np.full((len(counts), n_types), 1.0 / n_types, dtype=float)
    pos_mask = ~zero_mask
    if pos_mask.any():
        pos_counts = counts[pos_mask]
        pos_index = spatial_counts.index[pos_mask]
        if method == "nnls":
            pos_weights = _fit_nnls(profiles, pos_counts, pos_index)
        elif method == "varw_nnls":
            pos_weights = _fit_varw_nnls(profiles, pos_counts, pos_index)
        elif method == "poisson_mle":
            pos_weights = _fit_poisson_mle(profiles, pos_counts, pos_index, max_iter=max_iter)
        else:
            pos_weights = _fit_nb_mle(
                profiles, pos_counts, pos_index, dispersion=nb_dispersion, max_iter=max_iter
            )
        weights[pos_mask] = pos_weights
    return pd.DataFrame(weights, index=spatial_counts.index, columns=signature.profiles.columns)
