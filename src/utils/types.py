"""
Common data structures shared across the forecasting pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
# from turtle import pd
import pandas as pd



# ==============================================================================
# Validation
# ==============================================================================

@dataclass(slots=True)
class ValidationReport:
    """
    Stores validation results for a dataset.
    """

    passed: bool

    row_count: int

    column_count: int

    errors: list[str] = field(default_factory=list)

    warnings: list[str] = field(default_factory=list)

    def has_errors(self) -> bool:
        """
        Return True if validation errors exist.
        """
        return bool(self.errors)

    def has_warnings(self) -> bool:
        """
        Return True if validation warnings exist.
        """
        return bool(self.warnings)

@dataclass(slots=True)
class DatasetSplit:

    X_train: pd.DataFrame
    X_validation: pd.DataFrame
    X_test: pd.DataFrame

    y_train: pd.Series
    y_validation: pd.Series
    y_test: pd.Series