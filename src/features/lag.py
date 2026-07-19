"""
Lag Features

Generate lag features for forecasting models.

Responsibilities
----------------
- Previous values of selected numeric features
- Group-wise lag generation

No rolling statistics belong here.
"""

from __future__ import annotations

import pandas as pd

from src.config.config import (
    GROUP_COLUMNS,
    LAG_FEATURES,
    LAG_COLUMNS,
    TIME_COLUMN

)
from src.utils.logger import get_logger

logger = get_logger(__name__)


class LagFeatureEngineer:
    """
    Generate lag features for time-series forecasting.
    """

    def __init__(self) -> None:
        pass

    # ==========================================================
    # Public API
    # ==========================================================

    def run(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Generate lag features.

        Parameters
        ----------
        df : pd.DataFrame

        Returns
        -------
        pd.DataFrame
        """

        logger.info("Generating lag features...")

        engineered = df.copy()

        engineered = self._sort(engineered)

        for lag in LAG_FEATURES:

            engineered = self._create_lag(
                engineered,
                lag,
            )

        logger.info("Lag feature generation complete.")

        return engineered

    # ==========================================================
    # Helpers
    # ==========================================================

    @staticmethod
    def _sort(
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Ensure data is sorted before computing lags.
        """

        return df.sort_values(
            by=list(GROUP_COLUMNS) + [TIME_COLUMN]
        )

    @staticmethod
    def _create_lag(
        df: pd.DataFrame,
        lag: int,
    ) -> pd.DataFrame:
        """
        Create lag features.

        Parameters
        ----------
        lag : int
            Number of periods to lag.
        """

        missing = set(LAG_COLUMNS) - set(df.columns)

        if missing:
            raise ValueError(
                f"Missing lag source columns: {sorted(missing)}"
            )

        grouped = df.groupby(
            by=list(GROUP_COLUMNS),
            sort=False,
        )

        for column in LAG_COLUMNS:

            df[f"{column}_lag_{lag}"] = (
                grouped[column]
                .shift(lag)
            )

        return df