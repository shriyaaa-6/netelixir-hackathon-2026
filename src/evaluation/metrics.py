"""
Evaluation Metrics.

Compute regression metrics for forecasting models.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)


class RegressionMetrics:
    """
    Regression evaluation metrics.
    """

    @staticmethod
    def mae(
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> float:
        """
        Mean Absolute Error.
        """
        return float(
            mean_absolute_error(
                y_true,
                y_pred,
            )
        )

    @staticmethod
    def rmse(
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> float:
        """
        Root Mean Squared Error.
        """
        return float(
            np.sqrt(
                mean_squared_error(
                    y_true,
                    y_pred,
                )
            )
        )

    @staticmethod
    @staticmethod
    def mape(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        epsilon: float = 1e-8,
    ) -> float:
        """
        Mean Absolute Percentage Error.

        Zero (or near-zero) actuals are excluded to avoid
        division-by-zero blowups.
        """
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)

        mask = np.abs(y_true) > epsilon

        if not mask.any():
            return float("nan")

        return float(
            np.mean(
                np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])
            )
        )

    @staticmethod
    def smape(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        epsilon: float = 1e-8,
    ) -> float:
        """
        Symmetric Mean Absolute Percentage Error (0..2 scale).
        """
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)

        denom = np.abs(y_true) + np.abs(y_pred)
        mask = denom > epsilon

        if not mask.any():
            return float("nan")

        return float(
            np.mean(
                2.0 * np.abs(y_pred[mask] - y_true[mask]) / denom[mask]
            )
        )

    @staticmethod
    def wape(
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> float:
        """
        Weighted Absolute Percentage Error.

        Robust for revenue data with zeros; the standard
        accuracy metric for demand/revenue forecasting.
        """
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)

        denom = np.sum(np.abs(y_true))

        if denom == 0:
            return float("nan")

        return float(np.sum(np.abs(y_true - y_pred)) / denom)

    @staticmethod
    def r2(
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> float:
        """
        R² score.
        """
        return float(
            r2_score(
                y_true,
                y_pred,
            )
        )

    @classmethod
    def evaluate(
        cls,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> dict[str, float]:
        """
        Compute all regression metrics.
        """

        return {
            "mae": cls.mae(
                y_true,
                y_pred,
            ),
            "rmse": cls.rmse(
                y_true,
                y_pred,
            ),
            "mape": cls.mape(
                y_true,
                y_pred,
            ),
            "smape": cls.smape(
                y_true,
                y_pred,
            ),
            "wape": cls.wape(
                y_true,
                y_pred,
            ),
            "r2": cls.r2(
                y_true,
                y_pred,
            ),
        }