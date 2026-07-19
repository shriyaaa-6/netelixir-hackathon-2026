"""
Data Cleaner

Cleans the standardized dataset after validation.

Responsibilities
----------------
- Remove duplicate rows
- Normalize text fields
- Remove invalid rows
- Handle empty strings
- Sort dataset

This module NEVER performs feature engineering.
"""

from __future__ import annotations

import pandas as pd

from src.config.config import (
    NUMERIC_COLUMNS,
    SORT_COLUMNS,
    TEXT_COLUMNS,
    VALID_PLATFORMS,
)

from src.utils.logger import get_logger

logger = get_logger(__name__)


class DataCleaner:
    """
    Clean standardized datasets.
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
        Clean the standardized dataset.

        Parameters
        ----------
        df : pd.DataFrame

        Returns
        -------
        pd.DataFrame
        """

        logger.info("Starting data cleaning...")

        cleaned = df.copy()

        cleaned = self._remove_duplicate_rows(cleaned)

        cleaned = self._normalize_text(cleaned)

        cleaned = self._remove_invalid_dates(cleaned)

        cleaned = self._remove_invalid_platforms(cleaned)

        cleaned = self._convert_empty_strings(cleaned)

        cleaned = self._remove_invalid_numeric_rows(cleaned)

        cleaned = self._sort_and_reset_index(cleaned)

        logger.info(
            "Cleaning completed."
        )

        logger.info(
            "Final dataset shape: %s",
            cleaned.shape,
        )

        return cleaned
        # ==========================================================
    # Cleaning Helpers
    # ==========================================================

    @staticmethod
    def _remove_duplicate_rows(
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Remove exact duplicate rows.
        """

        before = len(df)

        df = df.drop_duplicates()

        removed = before - len(df)

        if removed > 0:
            logger.info(
                "Removed %d duplicate row(s).",
                removed,
            )

        return df

    @staticmethod
    def _normalize_text(
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Normalize text columns.
        """

        for column in TEXT_COLUMNS:

            if column not in df.columns:
                continue

            df[column] = (
                df[column]
                .astype("string")
                .str.strip()
                .str.lower()
            )

        return df

    @staticmethod
    def _remove_invalid_dates(
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Remove rows with invalid dates.
        """

        before = len(df)

        df = df[df["date"].notna()]

        removed = before - len(df)

        if removed > 0:
            logger.warning(
                "Removed %d row(s) with invalid dates.",
                removed,
            )

        return df

    @staticmethod
    def _remove_invalid_platforms(
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Remove rows with unsupported platforms.
        """

        before = len(df)

        df = df[
            df["platform"].isin(
                VALID_PLATFORMS
            )
        ]

        removed = before - len(df)

        if removed > 0:
            logger.warning(
                "Removed %d row(s) with invalid platforms.",
                removed,
            )

        return df

    @staticmethod
    def _convert_empty_strings(
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Convert empty or whitespace-only strings to NA.
        """

        for column in TEXT_COLUMNS:

            if column not in df.columns:
                continue

            df[column] = (
                df[column]
                .replace(
                    r"^\s*$",
                    pd.NA,
                    regex=True,
                )
            )

        return df

    @staticmethod
    def _remove_invalid_numeric_rows(
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Remove rows containing negative numeric values.
        """

        before = len(df)

        mask = pd.Series(
            True,
            index=df.index,
        )

        for column in NUMERIC_COLUMNS:

            if column not in df.columns:
                continue

            mask &= (
                df[column].isna()
                | (df[column] >= 0)
            )

        df = df[mask]

        removed = before - len(df)

        if removed > 0:
            logger.warning(
                "Removed %d row(s) with invalid numeric values.",
                removed,
            )

        return df

    @staticmethod
    def _sort_and_reset_index(
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Sort the dataset and reset the index.
        """

        return (
            df.sort_values(
                by=SORT_COLUMNS
            )
            .reset_index(
                drop=True
            )
        )