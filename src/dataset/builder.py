"""
Dataset Builder

Prepare the engineered dataset for model training.

Responsibilities
----------------
- Select target
- Select features
- Remove unusable rows
- Validate dataset

Does NOT split the data.
"""

from __future__ import annotations

import pandas as pd

from src.config.config import (
    DROP_FEATURE_NA,
    DROP_TARGET_NA,
    FEATURE_EXCLUDE_COLUMNS,
    REQUIRED_FEATURE_COLUMNS,
    TARGET_COLUMN,
)

from src.utils.logger import get_logger

logger = get_logger(__name__)


class DatasetBuilder:
    """
    Build the final training dataset.
    """

    def __init__(self) -> None:
        pass

    # ==========================================================
    # Public API
    # ==========================================================

    def run(
        self,
        df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.Series]:
        """
        Build the training dataset.

        Parameters
        ----------
        df : pd.DataFrame

        Returns
        -------
        tuple[pd.DataFrame, pd.Series]
            Feature matrix X and target y.
        """

        logger.info("Building training dataset...")

        dataset = df.copy()

        self._validate_target(dataset)

        dataset = self._drop_invalid_rows(dataset)

        X = self._build_features(dataset)

        y = self._build_target(dataset)

        self._validate_output(X, y)

        logger.info(
            "Dataset built successfully."
        )

        logger.info(
            "X shape: %s | y shape: %s",
            X.shape,
            y.shape,
        )

        return X, y
        # ==========================================================
    # Validation
    # ==========================================================

    @staticmethod
    def _validate_target(
        df: pd.DataFrame,
    ) -> None:
        """
        Ensure the target column exists.
        """

        if TARGET_COLUMN not in df.columns:

            raise ValueError(
                f"Missing target column: {TARGET_COLUMN}"
            )

    @staticmethod
    def _drop_invalid_rows(
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Remove unusable rows.
        """

        before = len(df)

        if DROP_TARGET_NA:

            df = df.dropna(
                subset=[TARGET_COLUMN]
            )

        if DROP_FEATURE_NA:

            df = df.dropna(
                subset= REQUIRED_FEATURE_COLUMNS
            )

        removed = before - len(df)

        if removed:

            logger.info(
                "Dropped %d unusable rows.",
                removed,
            )

        return df

    @staticmethod
    @staticmethod
    def _build_features(
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Build feature matrix.

        NOTE: 'date' is intentionally retained here so the
        splitter can perform a chronological, leakage-free
        split. It is dropped after splitting.
        """
        return df.drop(columns=[TARGET_COLUMN])

    @staticmethod
    def _build_target(
        df: pd.DataFrame,
    ) -> pd.Series:
        """
        Build target vector.
        """

        return df[TARGET_COLUMN]

    @staticmethod
    def _validate_output(
        X: pd.DataFrame,
        y: pd.Series,
    ) -> None:
        """
        Validate output dataset.
        """

        if len(X) != len(y):

            raise RuntimeError(
                "Feature and target lengths differ."
            )

        if X.empty:

            raise RuntimeError(
                "Feature matrix is empty."
            )

        if y.empty:

            raise RuntimeError(
                "Target vector is empty."
            )