"""
Dataset Splitter

Split datasets for time-series forecasting.

Responsibilities
----------------
- Preserve chronological order
- Create train/validation/test datasets
- Prevent data leakage

Never shuffle data.
"""

from __future__ import annotations

from src.utils.types import DatasetSplit

import pandas as pd

from src.config.config import (
    TEST_HORIZON,
    VALIDATION_HORIZON,
)

from src.utils.logger import get_logger

logger = get_logger(__name__)


class TimeSeriesSplitter:
    """
    Split datasets chronologically.
    """

    def __init__(self) -> None:
        pass

    # ==========================================================
    # Public API
    # ==========================================================

    def run(
        self,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> tuple[
        pd.DataFrame,
        pd.DataFrame,
        pd.DataFrame,
        pd.Series,
        pd.Series,
        pd.Series,
    ]:
        """
        Split the dataset.
        """

        logger.info(
            "Performing chronological split..."
        )

        self._validate(X, y)

        train_end = len(X) - (
            VALIDATION_HORIZON + TEST_HORIZON
        )

        validation_end = len(X) - TEST_HORIZON

        X_train = X.iloc[:train_end]

        y_train = y.iloc[:train_end]

        X_validation = X.iloc[
            train_end:validation_end
        ]

        y_validation = y.iloc[
            train_end:validation_end
        ]

        X_test = X.iloc[
            validation_end:
        ]

        y_test = y.iloc[
            validation_end:
        ]

        logger.info(
            "Train: %d rows",
            len(X_train),
        )

        logger.info(
            "Validation: %d rows",
            len(X_validation),
        )

        logger.info(
            "Test: %d rows",
            len(X_test),
        )

        return DatasetSplit(
            X_train=X_train,
            X_validation=X_validation,
            X_test=X_test,
            y_train=y_train,
            y_validation=y_validation,
            y_test=y_test,
        )
    @staticmethod
    def _validate(
        X: pd.DataFrame,
        y: pd.Series,
    ) -> None:
        """
        Validate inputs.
        """

        if len(X) != len(y):

            raise RuntimeError(
                "Feature and target lengths differ."
            )

        minimum = (
            VALIDATION_HORIZON
            + TEST_HORIZON
            + 1
        )

        if len(X) < minimum:

            raise RuntimeError(
                "Dataset is too small "
                "for requested split."
            )