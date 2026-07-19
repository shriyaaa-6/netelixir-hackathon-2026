"""
Data Validator

Validates the standardized dataset before cleaning and feature engineering.

Responsibilities
----------------
- Verify schema
- Validate data quality
- Detect anomalies
- Produce a validation report

This module NEVER modifies the dataset.
"""

from __future__ import annotations

import pandas as pd

from src.config.config import (
    NUMERIC_COLUMNS,
    REQUIRED_COLUMNS,
    STANDARD_COLUMNS,
    VALID_PLATFORMS,
)
from src.utils.logger import get_logger
from src.utils.types import ValidationReport

logger = get_logger(__name__)


class DataValidator:
    """
    Validate standardized datasets.
    """

    def __init__(self) -> None:
        pass

    # ==========================================================
    # Public API
    # ==========================================================

    def run(
        self,
        df: pd.DataFrame,
    ) -> ValidationReport:
        """
        Validate the standardized dataset.

        Parameters
        ----------
        df : pd.DataFrame

        Returns
        -------
        ValidationReport
        """

        logger.info("Starting dataset validation...")

        report = ValidationReport(
            passed=True,
            row_count=len(df),
            column_count=len(df.columns),
        )

        self._validate_empty(df, report)

        if report.has_errors():
            report.passed = False
            self._log_report(report)
            return report

        self._validate_columns(df, report)
        self._validate_missing_values(df, report)
        self._validate_duplicate_rows(df, report)
        self._validate_duplicate_keys(df, report)
        self._validate_negative_values(df, report)
        self._validate_future_dates(df, report)
        self._validate_sorted_dates(df, report)
        self._validate_platform_values(df, report)

        report.passed = not report.has_errors()

        self._log_report(report)

        return report
        # ==========================================================
    # Validation Helpers
    # ==========================================================

    @staticmethod
    def _validate_empty(
        df: pd.DataFrame,
        report: ValidationReport,
    ) -> None:
        """
        Validate that the dataset is not empty.
        """

        if df.empty:
            report.errors.append(
                "Dataset is empty."
            )

    @staticmethod
    def _validate_columns(
        df: pd.DataFrame,
        report: ValidationReport,
    ) -> None:
        """
        Validate required standardized columns.
        """

        missing = [
            column
            for column in STANDARD_COLUMNS
            if column not in df.columns
        ]

        if missing:
            report.errors.append(
                f"Missing required columns: {missing}"
            )

    @staticmethod
    def _validate_missing_values(
        df: pd.DataFrame,
        report: ValidationReport,
    ) -> None:
        """
        Validate required columns for missing values.
        """

        for column in REQUIRED_COLUMNS:

            missing = int(df[column].isna().sum())

            if missing > 0:

                report.errors.append(
                    f"{column}: {missing} missing value(s)."
                )

    @staticmethod
    def _validate_duplicate_rows(
        df: pd.DataFrame,
        report: ValidationReport,
    ) -> None:
        """
        Detect duplicate rows.
        """

        duplicates = int(df.duplicated().sum())

        if duplicates > 0:

            report.warnings.append(
                f"{duplicates} duplicate row(s) detected."
            )

    @staticmethod
    def _validate_duplicate_keys(
        df: pd.DataFrame,
        report: ValidationReport,
    ) -> None:
        """
        Detect duplicate business keys.
        """

        BUSINESS_KEY_COLUMNS = (
            "date",
            "platform",
            "campaign_name",
        )

        duplicates = int(
            df.duplicated(subset=BUSINESS_KEY_COLUMNS).sum()
        )

        if duplicates > 0:

            report.warnings.append(
                f"{duplicates} duplicate campaign records detected."
            )

    @staticmethod
    def _validate_negative_values(
        df: pd.DataFrame,
        report: ValidationReport,
    ) -> None:
        """
        Detect negative numeric values.
        """

        for column in NUMERIC_COLUMNS:

            invalid = int(
                invalid = int(
                    df[column]
                    .dropna()
                    .lt(0)
                    .sum()
                )
            )

            if invalid > 0:

                report.errors.append(
                    f"{column}: {invalid} negative value(s)."
                )

    @staticmethod
    def _validate_future_dates(
        df: pd.DataFrame,
        report: ValidationReport,
    ) -> None:
        """
        Detect future dates.
        """

        future = int(
            (
                df["date"] >
                pd.Timestamp.now().normalize()
            ).sum()
        )

        if future > 0:

            report.warnings.append(
                f"{future} future date(s) detected."
            )

    @staticmethod
    def _validate_sorted_dates(
        df: pd.DataFrame,
        report: ValidationReport,
    ) -> None:
        """
        Warn if dates are not sorted.
        """

        if not df["date"].is_monotonic_increasing:

            report.warnings.append(
                "Dataset is not sorted by date."
            )

    @staticmethod
    def _validate_platform_values(
        df: pd.DataFrame,
        report: ValidationReport,
    ) -> None:
        """
        Validate platform values.
        """

        invalid = (
            set(df["platform"].dropna().unique())
            - set(VALID_PLATFORMS)
        )

        if invalid:

            report.errors.append(
                f"Invalid platform values: {sorted(invalid)}"
            )

    # ==========================================================
    # Logging
    # ==========================================================

    @staticmethod
    def _log_report(
        report: ValidationReport,
    ) -> None:
        """
        Log validation summary.
        """

        logger.info(
            "Validation complete."
        )

        logger.info(
            "Rows: %d | Columns: %d",
            report.row_count,
            report.column_count,
        )

        if report.errors:

            logger.error(
                "Validation Errors:"
            )

            for error in report.errors:

                logger.error(error)

        if report.warnings:

            logger.warning(
                "Validation Warnings:"
            )

            for warning in report.warnings:

                logger.warning(warning)

        if report.passed:

            logger.info(
                "Validation PASSED."
            )

        else:

            logger.error(
                "Validation FAILED."
            )