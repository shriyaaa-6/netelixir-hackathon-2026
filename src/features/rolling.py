"""
Rolling Features

Generate rolling window statistics for forecasting models.

Responsibilities
----------------
- Rolling mean
- Rolling sum
- Rolling standard deviation

No lag features belong here.
"""

from __future__ import annotations

import pandas as pd

from src.config.config import (
    GROUP_COLUMNS,
    ROLLING_COLUMNS,
    ROLLING_WINDOWS,
    TIME_COLUMN,
)

from src.utils.logger import get_logger

logger = get_logger(__name__)


class RollingFeatureEngineer:
    """
    Generate rolling statistics.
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
        Generate rolling features.
        """

        logger.info("Generating rolling features...")

        engineered = df.copy()

        engineered = self._sort(engineered)

        missing = set(ROLLING_COLUMNS) - set(engineered.columns)

        if missing:
            raise ValueError(
                f"Missing rolling source columns: {sorted(missing)}"
            )

        for window in ROLLING_WINDOWS:

            engineered = self._create_window(
                engineered,
                window,
            )

        logger.info("Rolling feature generation complete.")

        return engineered
    
        # ==========================================================
    # Helpers
    # ==========================================================

    @staticmethod
    def _sort(
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Sort before computing rolling statistics.
        """

        return df.sort_values(
            by=list(GROUP_COLUMNS) + [TIME_COLUMN]
        )

    @staticmethod
    def _create_window(
        df: pd.DataFrame,
        window: int,
    ) -> pd.DataFrame:
        """
        Create rolling statistics for one window.
        """

        grouped = df.groupby(
            by=list(GROUP_COLUMNS),
            sort=False,
        )

        for column in ROLLING_COLUMNS:

          shifted = grouped[column].shift(1)

          grouped_shifted = shifted.groupby(
              [df[col] for col in GROUP_COLUMNS],
              sort=False,
          )

          df[f"{column}_rolling_mean_{window}"] = (
              grouped_shifted
              .rolling(window, min_periods=1)
              .mean()
              .reset_index(level=GROUP_COLUMNS, drop=True)
          )

          df[f"{column}_rolling_sum_{window}"] = (
              grouped_shifted
              .rolling(window, min_periods=1)
              .sum()
              .reset_index(level=GROUP_COLUMNS, drop=True)
          )

          df[f"{column}_rolling_std_{window}"] = (
              grouped_shifted
              .rolling(window, min_periods=1)
              .std()
              .reset_index(level=GROUP_COLUMNS, drop=True)
              .fillna(0.0)
          )

        return df
    