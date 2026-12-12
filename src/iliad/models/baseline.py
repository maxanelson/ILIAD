"""Cell-type composition baseline for spot-level protein prediction."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator
from sklearn.linear_model import LinearRegression
from sklearn.utils.validation import check_is_fitted

from iliad.models.base import ProteinModel


def _names(names: Sequence[str], expected: int, kind: str) -> tuple[str, ...]:
    if isinstance(names, str):
        raise ValueError(f"{kind} names must be a sequence of individual strings")
    result = tuple(names)
    if len(result) != expected:
        raise ValueError(f"Expected {expected} {kind} names, got {len(result)}")
    if any(not isinstance(name, str) or not name.strip() for name in result):
        raise ValueError(f"{kind} names must be nonempty strings")
    if len(set(result)) != len(result):
        raise ValueError(f"{kind} names must be unique")
    return result


class CellTypeBaseline(ProteinModel, BaseEstimator):
    """Predict protein abundance with an intercept and ordinary least squares.

    Inputs are cell-type proportions and, optionally, region indicator columns
    encoded using RNA-derived regions. Feature construction and preprocessing
    must use the training fold where applicable. Inputs are never standardized
    internally, so coefficients are expressed on the supplied feature scale.

    Proportions that sum to one are collinear with the intercept. Predictions
    remain defined but individual coefficients are not uniquely identifiable;
    scikit-learn reports a minimum-norm solution in this case.
    """

    def fit(
        self,
        features: ArrayLike,
        targets: ArrayLike,
        *,
        feature_names: Sequence[str],
        target_names: Sequence[str] | None = None,
    ) -> "CellTypeBaseline":
        x = np.asarray(features, dtype=float)
        y = np.asarray(targets, dtype=float)
        if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 1:
            raise ValueError("features must be a two-dimensional array with at least two spots and one feature")
        if y.ndim not in (1, 2) or y.shape[0] != x.shape[0]:
            raise ValueError("targets must have one row per feature row and one or more columns")
        if y.ndim == 2 and y.shape[1] == 0:
            raise ValueError("targets must include at least one protein")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("features and targets must contain only finite values")

        feature_names = _names(feature_names, x.shape[1], "feature")
        n_targets = 1 if y.ndim == 1 else y.shape[1]
        if target_names is None:
            target_names = [f"target_{index}" for index in range(n_targets)]
        target_names = _names(target_names, n_targets, "target")

        # Fit a fresh estimator so a failed refit does not partially overwrite
        # a previously usable model.
        estimator = LinearRegression()
        estimator.fit(x, y)
        self.estimator_ = estimator
        self.feature_names_ = feature_names
        self.target_names_ = target_names
        return self

    def predict(
        self, features: ArrayLike, *, feature_names: Sequence[str]
    ) -> NDArray[np.float64]:
        check_is_fitted(self, "estimator_")
        x = np.asarray(features, dtype=float)
        if x.ndim != 2 or x.shape[0] < 1:
            raise ValueError("features must be a two-dimensional array with at least one spot")
        names = _names(feature_names, x.shape[1], "feature")
        if names != self.feature_names_:
            raise ValueError("Prediction feature names and order must match the fitted model")
        if not np.isfinite(x).all():
            raise ValueError("features must contain only finite values")
        return self.estimator_.predict(x)

    def feature_importance(self) -> dict[str, dict[str, float]]:
        """Return the signed regression coefficients on the supplied input scale."""
        check_is_fitted(self, "estimator_")
        coefficients = np.atleast_2d(self.estimator_.coef_)
        return {
            target: {
                name: float(coefficient)
                for name, coefficient in zip(self.feature_names_, values, strict=True)
            }
            for target, values in zip(self.target_names_, coefficients, strict=True)
        }
