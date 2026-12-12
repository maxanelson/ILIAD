"""Leak-free RNA normalization and training-fold feature selection."""

from collections.abc import Sequence

import numpy as np
from scipy import sparse


def normalize_rna_log1p_cp10k(counts) -> np.ndarray:
    """Apply per-spot library-size normalization log1p(count / total * 1e4).

    Purely per-spot transformation with zero cross-spot or cross-section leakage.
    """
    if sparse.issparse(counts):
        csr = counts.tocsr().astype(float)
        totals = np.asarray(csr.sum(axis=1)).ravel()
        if (totals <= 0).any() or not np.isfinite(totals).all():
            raise ValueError("Every spot must have positive finite total RNA counts")
        scaled = sparse.diags(1e4 / totals) @ csr
        scaled.data = np.log1p(scaled.data)
        return scaled.toarray()
    arr = np.asarray(counts, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError("RNA counts must be a nonempty 2D spot-by-gene matrix")
    if not np.isfinite(arr).all() or (arr < 0).any():
        raise ValueError("RNA counts must be finite and nonnegative")
    totals = arr.sum(axis=1)
    if (totals <= 0).any():
        raise ValueError("Every spot must have positive total RNA counts")
    return np.log1p(arr / totals[:, None] * 1e4)


class FoldRNAPreprocessor:
    """Select high-variance genes and fit scaling strictly on training spots."""

    def __init__(
        self,
        *,
        n_hvg: int = 2000,
        min_spots_expressed: int = 10,
        exclude_genes: Sequence[str] = (),
        standardize: bool = True,
    ):
        self.n_hvg = int(n_hvg)
        self.min_spots_expressed = int(min_spots_expressed)
        self.exclude_genes = tuple(exclude_genes)
        self.standardize = bool(standardize)

    def fit(self, rna_log1p: np.ndarray, gene_names: Sequence[str]) -> "FoldRNAPreprocessor":
        x = np.asarray(rna_log1p, dtype=float)
        genes = tuple(gene_names)
        if x.ndim != 2 or x.shape[1] != len(genes):
            raise ValueError("rna_log1p columns must match gene_names")
        if not np.isfinite(x).all():
            raise ValueError("rna_log1p must be finite")

        excluded_keys = {g.replace("-", ".").upper() for g in self.exclude_genes}
        allowed = np.array(
            [g.replace("-", ".").upper() not in excluded_keys for g in genes], dtype=bool
        )
        detected = (x > 0).sum(axis=0)
        variances = x.var(axis=0)
        eligible = allowed & (detected >= self.min_spots_expressed) & (variances > 1e-10)
        if not eligible.any():
            eligible = allowed & (variances > 1e-10)
        if not eligible.any():
            raise ValueError("No eligible variable RNA genes remain in the training fold")

        eligible_idx = np.flatnonzero(eligible)
        k = min(self.n_hvg, len(eligible_idx))
        top_local = np.argsort(variances[eligible_idx], kind="mergesort")[::-1][:k]
        self.selected_indices_ = np.sort(eligible_idx[top_local])
        self.selected_genes_ = tuple(genes[i] for i in self.selected_indices_)

        sub = x[:, self.selected_indices_]
        self.mean_ = sub.mean(axis=0)
        self.scale_ = sub.std(axis=0)
        self.scale_[self.scale_ < 1e-8] = 1.0
        return self

    def transform(self, rna_log1p: np.ndarray, gene_names: Sequence[str]) -> np.ndarray:
        if not hasattr(self, "selected_indices_"):
            raise RuntimeError("FoldRNAPreprocessor must be fitted before transform")
        x = np.asarray(rna_log1p, dtype=float)
        genes = tuple(gene_names)
        if x.ndim != 2 or x.shape[1] != len(genes):
            raise ValueError("rna_log1p columns must match gene_names")
        if tuple(genes[i] for i in self.selected_indices_) != self.selected_genes_:
            lookup = {g: i for i, g in enumerate(genes)}
            try:
                cols = [lookup[g] for g in self.selected_genes_]
            except KeyError as error:
                raise ValueError(f"Missing required RNA gene at transform time: {error}") from error
            sub = x[:, cols]
        else:
            sub = x[:, self.selected_indices_]
        if self.standardize:
            return (sub - self.mean_) / self.scale_
        return sub

    def fit_transform(self, rna_log1p: np.ndarray, gene_names: Sequence[str]) -> np.ndarray:
        return self.fit(rna_log1p, gene_names).transform(rna_log1p, gene_names)
