"""
Feature Engineering Pipeline

Orchestrates all feature engineering modules.

Execution Order
---------------
1. Marketing Metrics
2. Calendar Features
3. Lag Features
4. Rolling Features
5. Encoding

This module contains NO feature engineering logic.
"""

from __future__ import annotations

import pandas as pd

from src.features.calendar import CalendarFeatureEngineer
from src.features.encoder import FeatureEncoder
from src.features.lag import LagFeatureEngineer
from src.features.metrics import MetricsFeatureEngineer
from src.features.rolling import RollingFeatureEngineer

from src.utils.logger import get_logger

logger = get_logger(__name__)


class FeatureEngineeringPipeline:
    """
    Orchestrates the complete feature engineering workflow.
    """

    def __init__(self) -> None:
        """
        Initialize the feature engineering pipeline.
        """

        self.pipeline = [
            MetricsFeatureEngineer(),
            CalendarFeatureEngineer(),
            LagFeatureEngineer(),
            RollingFeatureEngineer(),
            FeatureEncoder(),
        ]

        # self.pipeline = (
        #     MetricsFeatureEngineer(),
        #     CalendarFeatureEngineer(),
        #     LagFeatureEngineer(),
        #     RollingFeatureEngineer(),
        #     FeatureEncoder(),
        # )

    # ==========================================================
    # Public API
    # ==========================================================

    def run(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Generate all engineered features.

        Parameters
        ----------
        df : pd.DataFrame
            Clean standardized dataset.

        Returns
        -------
        pd.DataFrame
            Dataset containing all engineered features.
        """

        logger.info("Starting feature engineering...")

        features = df.copy()

        for stage in self.pipeline:

            logger.info(
                "Running %s...",
                stage.__class__.__name__,
            )

            before_rows = len(features)

            features = stage.run(features)

            after_rows = len(features)

            if before_rows != after_rows:

                raise RuntimeError(
                    f"{stage.__class__.__name__} changed "
                    f"row count ({before_rows} -> {after_rows}). "
                    "Feature engineering stages must not "
                    "add or remove rows."
                )

            logger.info(
                "%s completed. Dataset shape: %s",
                stage.__class__.__name__,
                features.shape,
            )

        logger.info(
            "Feature engineering complete."
        )

        logger.info(
            "Final feature matrix shape: %s",
            features.shape,
        )

        return features