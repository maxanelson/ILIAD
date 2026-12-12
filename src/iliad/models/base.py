"""Common interface for spot-level protein prediction models."""

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


class ProteinModel(ABC):
    """Predict one or more protein measurements from named spot features."""

    @abstractmethod
    def fit(
        self,
        features: ArrayLike,
        targets: ArrayLike,
        *,
        feature_names: Sequence[str],
        target_names: Sequence[str] | None = None,
    ) -> "ProteinModel":
        """Fit using training spots only.

        Rows must correspond to spots and feature columns to ``feature_names``.
        ``targets`` may have one column per protein or be a one-dimensional array.
        """

    @abstractmethod
    def predict(
        self, features: ArrayLike, *, feature_names: Sequence[str]
    ) -> NDArray[np.float64]:
        """Predict using the same ordered feature columns as the fitted model."""

    @abstractmethod
    def feature_importance(self) -> dict[str, dict[str, float]]:
        """Return a mapping from each target to its named feature coefficients."""
