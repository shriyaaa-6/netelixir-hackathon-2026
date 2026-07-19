"""
Weighted Ensemble.

Non-negative weights learned on validation predictions
via constrained least squares.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import nnls

from src.utils.logger import get_logger

logger = get_logger(__name__)


class WeightedEnsemble:

    def __init__(self) -> None:
        self.weights: dict[str, float] = {}
        self._model_order: list[str] = []

    def fit(
        self,
        predictions: dict[str, np.ndarray],
        y_true: np.ndarray,
    ) -> None:
        """
        Learn non-negative weights that best reconstruct y_true
        from the stacked model predictions (weights sum to 1).
        """
        self._model_order = list(predictions.keys())

        P = np.column_stack(
            [np.asarray(predictions[m], dtype=float) for m in self._model_order]
        )
        y = np.asarray(y_true, dtype=float)

        coef, _ = nnls(P, y)

        total = coef.sum()
        if total == 0:
            # Fallback: equal weights
            coef = np.ones_like(coef) / len(coef)
            total = coef.sum()

        weights = coef / total

        self.weights = {
            model: float(w)
            for model, w in zip(self._model_order, weights)
        }

        logger.info("Ensemble weights: %s", self.weights)

    def predict(
        self,
        predictions: dict[str, np.ndarray],
    ) -> np.ndarray:

        if not self.weights:
            raise RuntimeError("Ensemble has not been fitted.")

        ensemble = np.zeros_like(
            next(iter(predictions.values())), dtype=float
        )
        for model, weight in self.weights.items():
            ensemble += weight * np.asarray(predictions[model], dtype=float)

        return ensemble