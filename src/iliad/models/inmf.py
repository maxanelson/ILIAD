"""Cell-type-aware Integrative NMF (iNMF) followed by supervised Elastic Net."""

from collections.abc import Sequence
import warnings

import numpy as np
from scipy.linalg import cho_factor, solve_triangular
from scipy.optimize import nnls
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNetCV

from iliad.models.baseline import CellTypeBaseline
from iliad.models.elastic_net import _inner_cv_splits
from iliad.preprocessing import FoldRNAPreprocessor


class IntegrativeNMF:
    """Integrative NMF decomposing nonnegative spot RNA into shared (W) and niche-specific (V_d) programs.

    Minimizes:
        sum_d || X_d - H_d (W + V_d) ||_F^2 + lam * sum_d || H_d V_d ||_F^2
    subject to H_d >= 0, W >= 0, V_d >= 0.
    """

    def __init__(
        self,
        *,
        n_factors: int = 20,
        lam: float = 5.0,
        max_iter: int = 80,
        random_state: int = 42,
    ):
        self.n_factors = int(n_factors)
        self.lam = float(lam)
        self.max_iter = int(max_iter)
        self.random_state = int(random_state)

    def fit_transform(self, x: np.ndarray, strata: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        strata = np.asarray(strata, dtype=int)
        if x.ndim != 2 or (x < 0).any() or not np.isfinite(x).all():
            raise ValueError("iNMF input must be a finite nonnegative 2D matrix")
        n_spots, n_genes = x.shape
        unique_strata = sorted(set(strata.tolist()))
        k = min(self.n_factors, n_genes, max(2, n_spots // 2))
        rng = np.random.default_rng(self.random_state)
        eps = 1e-9

        scale = max(float(np.sqrt(x.mean() / max(k, 1))), 1e-3)
        W = rng.uniform(0.1, 1.0, size=(k, n_genes)) * scale
        V = {d: rng.uniform(0.05, 0.5, size=(k, n_genes)) * scale for d in unique_strata}
        H = {}
        X_by_d = {}
        idx_by_d = {}
        for d in unique_strata:
            idx = np.flatnonzero(strata == d)
            idx_by_d[d] = idx
            X_by_d[d] = x[idx]
            H[d] = rng.uniform(0.1, 1.0, size=(len(idx), k)) * scale

        lam = self.lam
        for _ in range(self.max_iter):
            # 1. Update H_d for each cell-type niche stratum
            for d in unique_strata:
                M_d = W + V[d]
                num = X_by_d[d] @ M_d.T
                den = H[d] @ (M_d @ M_d.T + lam * (V[d] @ V[d].T)) + eps
                H[d] *= num / den

            # 2. Update shared metagenes W across all strata
            w_num = np.zeros_like(W)
            w_den = np.zeros_like(W)
            for d in unique_strata:
                HtH = H[d].T @ H[d]
                w_num += H[d].T @ X_by_d[d]
                w_den += HtH @ (W + V[d])
            W *= w_num / (w_den + eps)

            # 3. Update stratum-specific shifts V_d
            for d in unique_strata:
                HtH = H[d].T @ H[d]
                v_num = H[d].T @ X_by_d[d]
                v_den = HtH @ (W + (1.0 + lam) * V[d]) + eps
                V[d] *= v_num / v_den

        # Normalize shared factors W to unit L2 norm (absorbing scale into H_d and V_d)
        row_norms = np.linalg.norm(W, axis=1)
        row_norms[row_norms < eps] = 1.0
        W /= row_norms[:, None]
        for d in unique_strata:
            V[d] /= row_norms[:, None]
            H[d] *= row_norms[None, :]

        self.W_ = W
        self.V_ = V
        self.strata_ = tuple(unique_strata)
        # Compute exact global nonnegative projections identically for train and unseen spots.
        return self.transform(x, strata)

    def transform(self, x: np.ndarray, strata: np.ndarray) -> np.ndarray:
        """Project spots onto frozen shared (W) and niche-specific (V_d) factors via exact NNLS."""
        x = np.asarray(x, dtype=float)
        strata = np.asarray(strata, dtype=int)
        if x.ndim != 2 or (x < 0).any() or not np.isfinite(x).all():
            raise ValueError("iNMF input must be a finite nonnegative 2D matrix")
        k = self.W_.shape[0]
        eps = 1e-8
        H_out = np.empty((len(x), k), dtype=float)
        default_d = self.strata_[0]
        for d in set(strata.tolist()):
            idx = np.flatnonzero(strata == d)
            Vd = self.V_.get(d, self.V_[default_d])
            M = self.W_ + Vd
            gram = M @ M.T + self.lam * (Vd @ Vd.T) + eps * np.eye(k)
            # Cholesky reduction: min_{h>=0} h^T Q h - 2 (M x)^T h == min_{h>=0} ||R h - R^{-T} M x||^2
            R_upper, _ = cho_factor(gram, lower=False)
            R = np.triu(R_upper)
            rhs = solve_triangular(R.T, M @ x[idx].T, lower=True)
            for local_i, spot_i in enumerate(idx):
                H_out[spot_i], _ = nnls(R, rhs[:, local_i])
        return H_out


class CellTypeINMFModel:
    """Cell-type-aware iNMF factorization followed by supervised Elastic Net on residuals.

    Training-fold steps (zero leakage):
      1. Fit B0 (cell-type OLS) on training cell-type proportions -> training residuals.
      2. Cluster training cell-type proportions into D RNA-derived tissue niches via KMeans.
      3. Select top nonnegative log1p(CP10K) HVGs on the training fold and fit iNMF
         to separate shared gene programs (W) from niche-specific shifts (V_d).
      4. Standardize iNMF factor loadings H strictly on the training fold and fit
         ElasticNetCV (spatially grouped inner CV) to predict B0 residuals.
    """

    def __init__(
        self,
        *,
        n_factors: int = 20,
        n_niches: int = 5,
        lam: float = 5.0,
        n_hvg: int = 1500,
        min_spots_expressed: int = 10,
        exclude_genes: Sequence[str] = (),
        inmf_max_iter: int = 80,
        l1_ratios: Sequence[float] = (0.1, 0.5, 0.9),
        n_alphas: int = 30,
        inner_cv_folds: int = 4,
        en_max_iter: int = 4000,
        random_state: int = 42,
    ):
        self.n_factors = int(n_factors)
        self.n_niches = int(n_niches)
        self.lam = float(lam)
        self.n_hvg = int(n_hvg)
        self.min_spots_expressed = int(min_spots_expressed)
        self.exclude_genes = tuple(exclude_genes)
        self.inmf_max_iter = int(inmf_max_iter)
        self.l1_ratios = tuple(float(v) for v in l1_ratios)
        self.n_alphas = int(n_alphas)
        self.inner_cv_folds = int(inner_cv_folds)
        self.en_max_iter = int(en_max_iter)
        self.random_state = int(random_state)

    def fit(
        self,
        cell_types: np.ndarray,
        rna_log1p: np.ndarray,
        targets: np.ndarray,
        *,
        cell_type_names: Sequence[str],
        gene_names: Sequence[str],
        target_names: Sequence[str],
        inner_groups: np.ndarray | None = None,
    ) -> "CellTypeINMFModel":
        ct = np.asarray(cell_types, dtype=float)
        y = np.asarray(targets, dtype=float)
        if y.ndim == 1:
            y = y[:, None]

        self.cell_type_names_ = tuple(cell_type_names)
        self.target_names_ = tuple(target_names)
        self.b0_ = CellTypeBaseline().fit(
            ct, y, feature_names=self.cell_type_names_, target_names=self.target_names_
        )
        residuals = y - self.b0_.predict(ct, feature_names=self.cell_type_names_)

        n_clusters = min(self.n_niches, max(2, len(ct) // 10))
        self.niche_model_ = KMeans(
            n_clusters=n_clusters, n_init=10, random_state=self.random_state
        ).fit(ct)
        strata = self.niche_model_.labels_

        # Nonnegative log1p(CP10K) HVGs (standardize=False to preserve nonnegativity!)
        self.preprocessor_ = FoldRNAPreprocessor(
            n_hvg=self.n_hvg,
            min_spots_expressed=self.min_spots_expressed,
            exclude_genes=self.exclude_genes,
            standardize=False,
        )
        x_nonneg = self.preprocessor_.fit_transform(rna_log1p, gene_names)
        self.inmf_ = IntegrativeNMF(
            n_factors=self.n_factors,
            lam=self.lam,
            max_iter=self.inmf_max_iter,
            random_state=self.random_state,
        )
        H_train = self.inmf_.fit_transform(x_nonneg, strata)
        self.h_mean_ = H_train.mean(axis=0)
        self.h_scale_ = H_train.std(axis=0)
        self.h_scale_[self.h_scale_ < 1e-8] = 1.0
        H_scaled = (H_train - self.h_mean_) / self.h_scale_

        splits = _inner_cv_splits(len(ct), inner_groups, self.inner_cv_folds, self.random_state)
        self.estimators_ = {}
        self.selected_params_ = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            for col, target in enumerate(self.target_names_):
                est = ElasticNetCV(
                    l1_ratio=list(self.l1_ratios),
                    alphas=self.n_alphas,
                    eps=1e-2,
                    cv=splits,
                    max_iter=self.en_max_iter,
                    tol=1e-3,
                    n_jobs=-1,
                    random_state=self.random_state,
                )
                est.fit(H_scaled, residuals[:, col])
                self.estimators_[target] = est
                self.selected_params_[target] = {
                    "alpha": float(est.alpha_),
                    "l1_ratio": float(est.l1_ratio_),
                    "nonzero_factors": int(np.count_nonzero(np.abs(est.coef_) > 1e-10)),
                }
        return self

    def predict(
        self,
        cell_types: np.ndarray,
        rna_log1p: np.ndarray,
        *,
        cell_type_names: Sequence[str],
        gene_names: Sequence[str],
    ) -> np.ndarray:
        ct = np.asarray(cell_types, dtype=float)
        base = self.b0_.predict(ct, feature_names=cell_type_names)
        strata = self.niche_model_.predict(ct)
        x_nonneg = self.preprocessor_.transform(rna_log1p, gene_names)
        H_val = self.inmf_.transform(x_nonneg, strata)
        H_scaled = (H_val - self.h_mean_) / self.h_scale_
        preds = np.empty_like(base)
        for col, target in enumerate(self.target_names_):
            preds[:, col] = base[:, col] + self.estimators_[target].predict(H_scaled)
        return preds

    def feature_importance(self) -> dict[str, dict[str, float]]:
        return {
            target: {
                f"inmf_factor_{i}": float(coef)
                for i, coef in enumerate(self.estimators_[target].coef_)
                if abs(coef) > 1e-10
            }
            for target in self.target_names_
        }

    def top_factor_genes(self, top_n: int = 10) -> dict[str, list[tuple[str, float]]]:
        """Return top weighted genes in each shared iNMF gene program W_k."""
        genes = self.preprocessor_.selected_genes_
        result = {}
        for k in range(self.inmf_.W_.shape[0]):
            weights = self.inmf_.W_[k]
            order = np.argsort(weights)[::-1][:top_n]
            result[f"inmf_factor_{k}"] = [(genes[i], float(weights[i])) for i in order]
        return result
