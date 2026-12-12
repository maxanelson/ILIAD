"""Cell-type-controlled Elastic Net and Kernelized Elastic Net models."""

from collections.abc import Sequence
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.kernel_approximation import Nystroem
from sklearn.decomposition import PCA
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import GroupKFold, KFold

from iliad.models.baseline import CellTypeBaseline
from iliad.preprocessing import FoldRNAPreprocessor


def _inner_cv_splits(n_samples: int, inner_groups: np.ndarray | None, n_splits: int, seed: int):
    if inner_groups is not None:
        unique_groups = np.unique(inner_groups)
        if len(unique_groups) >= 2:
            k = min(n_splits, len(unique_groups))
            return list(GroupKFold(n_splits=k).split(np.zeros(n_samples), groups=inner_groups))
    k = min(n_splits, max(2, n_samples // 5))
    return list(KFold(n_splits=k, shuffle=True, random_state=seed).split(np.zeros(n_samples)))


class CellTypeElasticNet:
    """Predict ligand proteins using explicit cell-type control + Elastic Net on RNA.

    Fits B0 (cell-type OLS) strictly on training spots, then tunes Elastic Net
    on training-fold RNA expression to predict the cell-type residual using
    spatially grouped inner CV. This prevents L1 penalties from starving
    cell-type weights and isolates incremental RNA signal beyond cell-type
    composition.
    """

    def __init__(
        self,
        *,
        n_hvg: int = 2000,
        min_spots_expressed: int = 10,
        exclude_genes: Sequence[str] = (),
        l1_ratios: Sequence[float] = (0.1, 0.5, 0.9),
        n_alphas: int = 30,
        inner_cv_folds: int = 4,
        max_iter: int = 4000,
        random_state: int = 42,
    ):
        self.n_hvg = int(n_hvg)
        self.min_spots_expressed = int(min_spots_expressed)
        self.exclude_genes = tuple(exclude_genes)
        self.l1_ratios = tuple(float(v) for v in l1_ratios)
        self.n_alphas = int(n_alphas)
        self.inner_cv_folds = int(inner_cv_folds)
        self.max_iter = int(max_iter)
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
    ) -> "CellTypeElasticNet":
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

        self.preprocessor_ = FoldRNAPreprocessor(
            n_hvg=self.n_hvg,
            min_spots_expressed=self.min_spots_expressed,
            exclude_genes=self.exclude_genes,
            standardize=True,
        )
        x_rna = self.preprocessor_.fit_transform(rna_log1p, gene_names)
        splits = _inner_cv_splits(len(ct), inner_groups, self.inner_cv_folds, self.random_state)

        self.estimators_ = {}
        self.selected_params_ = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            for col, target in enumerate(self.target_names_):
                r = residuals[:, col]
                est = ElasticNetCV(
                    l1_ratio=list(self.l1_ratios),
                    alphas=self.n_alphas,
                    eps=1e-2,
                    cv=splits,
                    max_iter=self.max_iter,
                    tol=1e-3,
                    n_jobs=-1,
                    random_state=self.random_state,
                )
                est.fit(x_rna, r)
                self.estimators_[target] = est
                self.selected_params_[target] = {
                    "alpha": float(est.alpha_),
                    "l1_ratio": float(est.l1_ratio_),
                    "nonzero_genes": int(np.count_nonzero(np.abs(est.coef_) > 1e-10)),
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
        x_rna = self.preprocessor_.transform(rna_log1p, gene_names)
        preds = np.empty_like(base)
        for col, target in enumerate(self.target_names_):
            preds[:, col] = base[:, col] + self.estimators_[target].predict(x_rna)
        return preds

    def feature_importance(self) -> dict[str, dict[str, float]]:
        genes = self.preprocessor_.selected_genes_
        return {
            target: {
                gene: float(coef)
                for gene, coef in zip(genes, self.estimators_[target].coef_, strict=True)
                if abs(coef) > 1e-10
            }
            for target in self.target_names_
        }


class KernelElasticNet:
    """Nonlinear Nystroem RBF Kernelized Elastic Net with explicit cell-type control.

    Fits B0 on cell-type proportions, compresses standardized training-fold HVGs
    via PCA, concatenates standardized cell-type weights + RNA PCs, maps them
    through an RBF Nystroem approximation, and selects (gamma, alpha, l1_ratio)
    via spatially grouped inner CV on the training fold.
    """

    def __init__(
        self,
        *,
        n_hvg: int = 2000,
        min_spots_expressed: int = 10,
        exclude_genes: Sequence[str] = (),
        n_pca: int = 50,
        n_components: int = 200,
        gamma_multipliers: Sequence[float] = (0.25, 1.0, 4.0),
        l1_ratios: Sequence[float] = (0.05, 0.25, 0.7),
        n_alphas: int = 20,
        inner_cv_folds: int = 4,
        max_iter: int = 4000,
        random_state: int = 42,
    ):
        self.n_hvg = int(n_hvg)
        self.min_spots_expressed = int(min_spots_expressed)
        self.exclude_genes = tuple(exclude_genes)
        self.n_pca = int(n_pca)
        self.n_components = int(n_components)
        self.gamma_multipliers = tuple(float(v) for v in gamma_multipliers)
        self.l1_ratios = tuple(float(v) for v in l1_ratios)
        self.n_alphas = int(n_alphas)
        self.inner_cv_folds = int(inner_cv_folds)
        self.max_iter = int(max_iter)
        self.random_state = int(random_state)

    def _build_joint_representation(self, ct: np.ndarray, x_rna_scaled: np.ndarray, fit: bool) -> np.ndarray:
        if fit:
            self.ct_mean_ = ct.mean(axis=0)
            self.ct_scale_ = ct.std(axis=0)
            self.ct_scale_[self.ct_scale_ < 1e-8] = 1.0
            n_pcs = min(self.n_pca, x_rna_scaled.shape[0] - 1, x_rna_scaled.shape[1])
            self.pca_ = PCA(n_components=n_pcs, random_state=self.random_state)
            z_rna = self.pca_.fit_transform(x_rna_scaled)
            self.pca_scale_ = z_rna.std(axis=0)
            self.pca_scale_[self.pca_scale_ < 1e-8] = 1.0
        else:
            z_rna = self.pca_.transform(x_rna_scaled)
        z_ct = (ct - self.ct_mean_) / self.ct_scale_
        z_rna = z_rna / self.pca_scale_
        return np.hstack([z_ct, z_rna])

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
    ) -> "KernelElasticNet":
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

        self.preprocessor_ = FoldRNAPreprocessor(
            n_hvg=self.n_hvg,
            min_spots_expressed=self.min_spots_expressed,
            exclude_genes=self.exclude_genes,
            standardize=True,
        )
        x_rna = self.preprocessor_.fit_transform(rna_log1p, gene_names)
        z_joint = self._build_joint_representation(ct, x_rna, fit=True)
        splits = _inner_cv_splits(len(ct), inner_groups, self.inner_cv_folds, self.random_state)

        base_gamma = 1.0 / max(z_joint.shape[1], 1)
        n_comp = min(self.n_components, len(ct))

        # Precompute Nystroem feature maps per candidate gamma strictly on training fold.
        candidate_maps = []
        for mult in self.gamma_multipliers:
            gamma = base_gamma * mult
            nystroem = Nystroem(
                kernel="rbf", gamma=gamma, n_components=n_comp, random_state=self.random_state
            )
            phi = nystroem.fit_transform(z_joint)
            phi_mean = phi.mean(axis=0)
            phi_std = phi.std(axis=0)
            phi_std[phi_std < 1e-8] = 1.0
            phi_scaled = (phi - phi_mean) / phi_std
            candidate_maps.append((gamma, nystroem, phi_mean, phi_std, phi_scaled))

        self.kernels_ = {}
        self.estimators_ = {}
        self.selected_params_ = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            for col, target in enumerate(self.target_names_):
                r = residuals[:, col]
                best_mse = float("inf")
                best_bundle = None
                for gamma, nystroem, phi_mean, phi_std, phi_scaled in candidate_maps:
                    est = ElasticNetCV(
                        l1_ratio=list(self.l1_ratios),
                        alphas=self.n_alphas,
                        eps=1e-2,
                        cv=splits,
                        max_iter=self.max_iter,
                        tol=1e-3,
                        n_jobs=-1,
                        random_state=self.random_state,
                    )
                    est.fit(phi_scaled, r)
                    mse = float(est.mse_path_.mean(axis=-1).min())
                    if mse < best_mse:
                        best_mse = mse
                        best_bundle = (gamma, nystroem, phi_mean, phi_std, est)
                gamma, nystroem, phi_mean, phi_std, est = best_bundle
                self.kernels_[target] = (nystroem, phi_mean, phi_std)
                self.estimators_[target] = est
                self.selected_params_[target] = {
                    "gamma": float(gamma),
                    "alpha": float(est.alpha_),
                    "l1_ratio": float(est.l1_ratio_),
                    "inner_cv_mse": float(best_mse),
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
        x_rna = self.preprocessor_.transform(rna_log1p, gene_names)
        z_joint = self._build_joint_representation(ct, x_rna, fit=False)
        preds = np.empty_like(base)
        for col, target in enumerate(self.target_names_):
            nystroem, phi_mean, phi_std = self.kernels_[target]
            phi = (nystroem.transform(z_joint) - phi_mean) / phi_std
            preds[:, col] = base[:, col] + self.estimators_[target].predict(phi)
        return preds

    def feature_importance(self) -> dict[str, dict[str, float]]:
        return {
            target: {
                f"nystroem_{i}": float(coef)
                for i, coef in enumerate(self.estimators_[target].coef_)
                if abs(coef) > 1e-10
            }
            for target in self.target_names_
        }
