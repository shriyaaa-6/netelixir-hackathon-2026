"""
Data Mapper

Standardizes platform-specific advertising datasets into a unified schema.

Responsibilities
----------------
- Validate required columns
- Rename columns
- Apply unit conversions
- Parse dates
- Add missing standard columns
- Cast standard data types
- Preserve row counts
- Concatenate all datasets

This module performs ONLY schema standardization.
It does NOT clean data or engineer features.
"""

from __future__ import annotations

from typing import Dict

import pandas as pd
# from scipy import datasets

from src.config.config import (
    NUMERIC_COLUMNS,
    STANDARD_COLUMNS,
    STANDARD_DTYPES,
)
from src.config.schema import (
    PlatformSchema,
    get_schema,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DataMapper:
    """
    Standardize platform-specific datasets into a single canonical schema.
    """

    def __init__(self) -> None:
      pass

    # ==========================================================
    # Public API
    # ==========================================================

    def run(
        self,
        datasets: Dict[str, pd.DataFrame],
    ) -> pd.DataFrame:
        """
        Standardize all platform datasets.

        Parameters
        ----------
        datasets : dict[str, pd.DataFrame]
            Raw platform datasets.

        Returns
        -------
        pd.DataFrame
            Unified standardized dataset.
        """
        if not datasets:
          raise ValueError(
              "No datasets were provided to the mapper."
          )

        logger.info("Starting schema mapping...")

        mapped_frames: list[pd.DataFrame] = []

        for platform, df in datasets.items():

            logger.info(
                "Mapping %s dataset...",
                platform.upper(),
            )

            mapped = self._map_platform(
                df=df,
                platform=platform,
            )

            mapped_frames.append(mapped)

        master_df = pd.concat(
            mapped_frames,
            ignore_index=True,
        )

        logger.info(
            "Schema mapping complete."
        )

        logger.info(
            "Master dataset shape: %s",
            master_df.shape,
        )

        return master_df

    # ==========================================================
    # Platform Mapping
    # ==========================================================

    def _map_platform(
        self,
        df: pd.DataFrame,
        platform: str,
    ) -> pd.DataFrame:
        """
        Standardize a single platform dataset.
        """

        original_rows = len(df)

        schema = get_schema(platform)

        self._validate_columns(
            df,
            schema,
        )

        df = self._rename_columns(
            df,
            schema,
        )

        df = self._convert_units(
            df,
            schema,
        )

        df = self._parse_dates(df)

        df["platform"] = platform

        df = self._ensure_columns(df)

        missing = set(STANDARD_COLUMNS) - set(df.columns)

        if missing:
            raise RuntimeError(
                f"Failed to produce standardized columns: {sorted(missing)}"
            )

        df = self._cast_dtypes(df)

        self._validate_row_count(
            before=original_rows,
            after=len(df),
            platform=platform,
        )

        logger.info(
            "%s mapping completed (%d rows).",
            platform.upper(),
            len(df),
        )

        return df.loc[:, STANDARD_COLUMNS]
        # ==========================================================
    # Validation
    # ==========================================================

    @staticmethod
    def _validate_columns(
        df: pd.DataFrame,
        schema: PlatformSchema,
    ) -> None:
        """
        Validate that all required columns exist.
        """

        missing = [
            column
            for column in schema.required_columns
            if column not in df.columns
        ]

        if missing:
            raise ValueError(
                f"{schema.name.upper()} dataset is missing "
                f"required column(s): {missing}"
            )

    # ==========================================================
    # Column Mapping
    # ==========================================================

    @staticmethod
    def _rename_columns(
        df: pd.DataFrame,
        schema: PlatformSchema,
    ) -> pd.DataFrame:
        """
        Rename platform-specific columns to the standard schema.
        """

        logger.debug(
            "Renaming columns for %s.",
            schema.name.upper(),
        )

        return df.rename(
            columns=schema.column_mapping
        ).copy()

    # ==========================================================
    # Unit Conversion
    # ==========================================================

    @staticmethod
    def _convert_units(
        df: pd.DataFrame,
        schema: PlatformSchema,
    ) -> pd.DataFrame:
        """
        Apply unit conversions defined in the schema.

        Example
        -------
        Google Ads stores spend in micros.
        """

        if not schema.unit_conversions:
            return df

        logger.debug(
            "Applying unit conversions."
        )

        for column, divisor in schema.unit_conversions.items():

            if column not in df.columns:
                continue

            df[column] = (
                pd.to_numeric(
                    df[column],
                    errors="coerce",
                )
                / divisor
            )

        return df

    # ==========================================================
    # Date Parsing
    # ==========================================================

    @staticmethod
    def _parse_dates(
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Convert the standard date column to datetime.
        """

        logger.debug("Parsing dates.")

        df["date"] = pd.to_datetime(
            df["date"],
            errors="coerce",
        )

        invalid_dates = df["date"].isna().sum()

        if invalid_dates:

            raise ValueError(
                f"Found {invalid_dates} invalid date values."
            )

        return df

    # ==========================================================
    # Standard Columns
    # ==========================================================

    @staticmethod
    def _ensure_columns(
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Ensure every standardized column exists.
        """

        for column in STANDARD_COLUMNS:

            if column not in df.columns:

                df[column] = pd.NA

        return df
    

    # ==========================================================
    # Data Types
    # ==========================================================

    @staticmethod
    def _cast_dtypes(
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Cast standardized columns to configured data types.
        """

        logger.debug(
            "Casting data types."
        )

        # Numeric columns
        for column in NUMERIC_COLUMNS:

            if column in df.columns:

                df[column] = pd.to_numeric(
                    df[column],
                    errors="coerce",
                )

        # Remaining configured dtypes
        for column, dtype in STANDARD_DTYPES.items():

            if column == "date":
                continue

            if column in NUMERIC_COLUMNS:
                continue

            if column not in df.columns:
                continue

            df[column] = df[column].astype(dtype)

        return df

    # ==========================================================
    # Row Count Validation
    # ==========================================================

    @staticmethod
    def _validate_row_count(
        before: int,
        after: int,
        platform: str,
    ) -> None:
        """
        Ensure mapping never changes row counts.
        """

        if before != after:

            raise RuntimeError(
                f"{platform.upper()} row count changed "
                f"during mapping "
                f"({before} -> {after})."
            )