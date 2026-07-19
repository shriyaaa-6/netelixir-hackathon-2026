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
    def mape(
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> float:
        """
        Mean Absolute Percentage Error.
        """
        return float(
            mean_absolute_percentage_error(
                y_true,
                y_pred,
            )
        )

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
            "r2": cls.r2(
                y_true,
                y_pred,
            ),
        }