"""
XGBoost Forecasting Model

Wrapper around XGBoost regressor for revenue forecasting.
"""

from __future__ import annotations

import joblib
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from src.config.config import MODEL_DIR, SEED
from src.utils.logger import get_logger

logger = get_logger(__name__)


class XGBoostModel:
    """
    XGBoost regression model wrapper.
    """

    def __init__(
        self,
        *,
        n_estimators: int = 500,
        learning_rate: float = 0.05,
        max_depth: int = 6,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        random_state: int = SEED,
    ) -> None:

        self.model = XGBRegressor(
            objective="reg:squarederror",
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            random_state=random_state,
            n_jobs=-1,
        )

    # ==========================================================
    # Training
    # ==========================================================

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> None:
        """
        Train the XGBoost model.
        """

        logger.info("Training XGBoost model...")

        self.model.fit(
            X_train,
            y_train,
        )

        logger.info("XGBoost training completed.")

    # ==========================================================
    # Prediction
    # ==========================================================

    def predict(
        self,
        X: pd.DataFrame,
    ) -> np.ndarray:
        """
        Predict using trained model.
        """

        logger.info(
            "Generating XGBoost predictions..."
        )

        predictions = self.model.predict(X)

        return np.asarray(predictions)

    # ==========================================================
    # Persistence
    # ==========================================================

    def save(
        self,
        filename: str = "xgboost.pkl",
    ) -> Path:
        """
        Save trained model.
        """

        MODEL_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        path = MODEL_DIR / filename

        joblib.dump(
            self.model,
            path,
        )

        logger.info(
            "Saved XGBoost model to %s",
            path,
        )

        return path

    @classmethod
    def load(
        cls,
        path: Path,
    ) -> "XGBoostModel":
        """
        Load saved model.
        """

        instance = cls()

        instance.model = joblib.load(path)

        logger.info(
            "Loaded XGBoost model from %s",
            path,
        )

        return instance

    # ==========================================================
    # Utilities
    # ==========================================================

    @property
    def feature_importances_(self) -> np.ndarray:
        """
        Return feature importances.
        """

        return self.model.feature_importances_