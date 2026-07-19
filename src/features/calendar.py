"""
Calendar Features

Generate calendar-based features from the standardized date column.

Responsibilities
----------------
- Day of week
- Day of month
- Day of year
- Week of year
- Month
- Quarter
- Year
- Weekend flag
- Month start/end
- Quarter start/end

No lag or rolling features belong here.
"""

from __future__ import annotations

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


class CalendarFeatureEngineer:
    """
    Generate calendar features from dates.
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
        Generate calendar features.

        Parameters
        ----------
        df : pd.DataFrame

        Returns
        -------
        pd.DataFrame
        """

        logger.info("Generating calendar features...")

        engineered = df.copy()

        date = engineered["date"]

        engineered["day_of_week"] = date.dt.dayofweek
        engineered["day_of_month"] = date.dt.day
        engineered["day_of_year"] = date.dt.dayofyear
        engineered["week_of_year"] = date.dt.isocalendar().week.astype("int32")
        engineered["month"] = date.dt.month
        engineered["quarter"] = date.dt.quarter
        engineered["year"] = date.dt.year

        engineered["is_weekend"] = (
            date.dt.dayofweek >= 5
        ).astype("int8")

        engineered["is_month_start"] = (
            date.dt.is_month_start
        ).astype("int8")

        engineered["is_month_end"] = (
            date.dt.is_month_end
        ).astype("int8")

        engineered["is_quarter_start"] = (
            date.dt.is_quarter_start
        ).astype("int8")

        engineered["is_quarter_end"] = (
            date.dt.is_quarter_end
        ).astype("int8")

        logger.info(
            "Calendar features generated."
        )

        return engineered