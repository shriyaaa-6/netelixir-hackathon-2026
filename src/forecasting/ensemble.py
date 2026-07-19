"""
Weighted Ensemble.

Combine predictions from multiple forecasting models.
"""

from __future__ import annotations

import numpy as np

from src.utils.logger import get_logger

import json

from pathlib import Path

logger = get_logger(__name__)


class WeightedEnsemble:
    """
    Weighted average ensemble using inverse RMSE.
    """

    def __init__(self) -> None:
        self.weights: dict[str, float] = {}

    # ==========================================================
    # Weight Calculation
    # ==========================================================

    def fit(
        self,
        metrics: dict[str, dict[str, float]],
    ) -> None:
        """
        Learn ensemble weights from validation metrics.

        Parameters
        ----------
        metrics
            Example:

            {
                "xgboost": {"rmse": 560},
                "lightgbm": {"rmse": 610},
                "catboost": {"rmse": 640},
            }
        """

        inverse_rmse = {
            model: 1.0 / values["rmse"]
            for model, values in metrics.items()
        }

        total = sum(inverse_rmse.values())

        self.weights = {
            model: weight / total
            for model, weight in inverse_rmse.items()
        }

        logger.info(
            "Ensemble weights: %s",
            self.weights,
        )

    # ==========================================================
    # Prediction
    # ==========================================================

    def predict(
        self,
        predictions: dict[str, np.ndarray],
    ) -> np.ndarray:
        """
        Generate weighted ensemble prediction.
        """

        if not self.weights:
            raise RuntimeError(
                "Ensemble has not been fitted."
            )

        ensemble = np.zeros_like(
            next(iter(predictions.values())),
            dtype=float,
        )

        for model, prediction in predictions.items():

            ensemble += (
                self.weights[model] * prediction
            )

        return ensemble

    def load_weights(self, path: Path) -> None:
        """
        Load ensemble weights from disk.
        """

        with open(path, "r") as f:
            self.weights = json.load(f)

        logger.info("Loaded ensemble weights from %s", path)