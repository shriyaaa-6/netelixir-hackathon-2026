"""
Marketing Metrics

Create derived marketing metrics from the standardized dataset.

Responsibilities
----------------
- CTR
- CPC
- CPM
- ROAS
- Conversion Rate

No lag or rolling features belong here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


class MetricsFeatureEngineer:
    """
    Generate marketing KPI features.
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
        Generate marketing metrics.

        Parameters
        ----------
        df : pd.DataFrame

        Returns
        -------
        pd.DataFrame
        """

        logger.info("Generating marketing metrics...")

        engineered = df.copy()

        engineered = self._create_ctr(engineered)

        engineered = self._create_cpc(engineered)

        engineered = self._create_cpm(engineered)

        engineered = self._create_roas(engineered)

        engineered = self._create_conversion_rate(engineered)

        logger.info(
            "Marketing metrics generated."
        )

        return engineered

    # ==========================================================
    # CTR
    # ==========================================================

    @staticmethod
    def _create_ctr(
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Click Through Rate.
        """

        df["ctr"] = (
            df["clicks"]
            .div(df["impressions"].replace(0, np.nan))
            .fillna(0.0)
        )

        return df

    # ==========================================================
    # CPC
    # ==========================================================

    @staticmethod
    def _create_cpc(
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Cost Per Click.
        """

        df["cpc"] = (
    df["clicks"]
    .div(df["impressions"].replace(0, np.nan))
    .fillna(0.0)
)

        return df

    # ==========================================================
    # CPM
    # ==========================================================

    @staticmethod
    def _create_cpm(
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Cost Per 1000 Impressions.
        """

        df["cpm"] = (
    df["spend"]
    .mul(1000)
    .div(df["impressions"].replace(0, np.nan))
    .fillna(0.0)
)

        return df

    # ==========================================================
    # ROAS
    # ==========================================================

    @staticmethod
    def _create_roas(
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Return On Ad Spend.
        """

        df["roas"] = (
    df["revenue"]
    .div(df["spend"].replace(0, np.nan))
    .fillna(0.0)
)

        return df

    # ==========================================================
    # Conversion Rate
    # ==========================================================

    @staticmethod
    def _create_conversion_rate(
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Conversion Rate.
        """

        df["conversion_rate"] = (
    df["conversions"]
    .div(df["clicks"].replace(0, np.nan))
    .fillna(0.0)
)

        return df