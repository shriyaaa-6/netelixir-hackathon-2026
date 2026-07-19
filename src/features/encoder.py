"""
Feature Encoder

Encode categorical features for machine learning models.

Responsibilities
----------------
- One-hot encoding
- Label encoding
- Config-driven encoding

No scaling or normalization belongs here.
"""

from __future__ import annotations

import pandas as pd
from sklearn.preprocessing import LabelEncoder

from src.config.config import (
    CATEGORICAL_COLUMNS,
    ENCODING_METHOD,
)

from src.utils.logger import get_logger

logger = get_logger(__name__)


class FeatureEncoder:
    """
    Encode categorical features.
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
        Encode categorical columns.
        """

        logger.info("Encoding categorical features...")

        encoded = df.copy()

        missing = set(CATEGORICAL_COLUMNS) - set(encoded.columns)

        if missing:
            raise ValueError(
                f"Missing categorical columns: {sorted(missing)}"
            )

        if ENCODING_METHOD == "none":

            logger.info("Skipping encoding.")
            return encoded

        if ENCODING_METHOD == "onehot":

            encoded = self._one_hot_encode(encoded)

        elif ENCODING_METHOD == "label":

            encoded = self._label_encode(encoded)

        else:

            raise ValueError(
                f"Unsupported encoding method: {ENCODING_METHOD}"
            )

        logger.info("Encoding complete.")

        return encoded
        # ==========================================================
    # Helpers
    # ==========================================================

    @staticmethod
    def _one_hot_encode(
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Apply one-hot encoding.
        """

        return pd.get_dummies(
            df,
            columns=list(CATEGORICAL_COLUMNS),
            drop_first=False,
            dtype="int8",
        )

    @staticmethod
    def _label_encode(
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Apply label encoding.
        """

        for column in CATEGORICAL_COLUMNS:

            encoder = LabelEncoder()

            df[column] = encoder.fit_transform(
                df[column].astype(str)
            )

        return df