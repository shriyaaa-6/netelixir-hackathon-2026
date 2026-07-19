"""
Dataset Splitter

Chronological, leakage-free split for panel (multi-series)
time-series data.
"""

from __future__ import annotations

import pandas as pd

from src.config.config import (
    TEST_HORIZON,
    VALIDATION_HORIZON,
    TIME_COLUMN,
)
from src.utils.types import DatasetSplit
from src.utils.logger import get_logger

logger = get_logger(__name__)


class TimeSeriesSplitter:
    """
    Split panel datasets by DATE (not by row position).
    """

    def run(
        self,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> DatasetSplit:

        logger.info("Performing date-based chronological split...")

        self._validate(X, y)

        if TIME_COLUMN not in X.columns:
            raise RuntimeError(
                f"Splitter requires the '{TIME_COLUMN}' column. "
                "Ensure the builder keeps it in the feature matrix."
            )

        dates = pd.to_datetime(X[TIME_COLUMN])

        # Unique, ordered dates define the time axis across ALL series.
        unique_dates = pd.Index(sorted(dates.unique()))

        minimum_dates = VALIDATION_HORIZON + TEST_HORIZON + 1
        if len(unique_dates) < minimum_dates:
            raise RuntimeError(
                f"Only {len(unique_dates)} unique dates; "
                f"need at least {minimum_dates} for the requested split."
            )

        test_start = unique_dates[-TEST_HORIZON]
        val_start = unique_dates[-(TEST_HORIZON + VALIDATION_HORIZON)]

        train_mask = dates < val_start
        val_mask = (dates >= val_start) & (dates < test_start)
        test_mask = dates >= test_start

        # Drop the date column from features before training.
        X_features = X.drop(columns=[TIME_COLUMN])

        split = DatasetSplit(
            X_train=X_features[train_mask.values],
            X_validation=X_features[val_mask.values],
            X_test=X_features[test_mask.values],
            y_train=y[train_mask.values],
            y_validation=y[val_mask.values],
            y_test=y[test_mask.values],
        )

        logger.info(
            "Train: %d rows | Validation: %d rows | Test: %d rows",
            len(split.X_train),
            len(split.X_validation),
            len(split.X_test),
        )
        logger.info(
            "Train dates < %s | Val [%s, %s) | Test >= %s",
            val_start.date(), val_start.date(),
            test_start.date(), test_start.date(),
        )

        return split

    @staticmethod
    def _validate(X: pd.DataFrame, y: pd.Series) -> None:
        if len(X) != len(y):
            raise RuntimeError("Feature and target lengths differ.")