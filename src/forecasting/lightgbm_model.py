"""
LightGBM Forecasting Model

Wrapper around LightGBM regressor for revenue forecasting.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from src.config.config import MODEL_DIR, SEED
from src.utils.logger import get_logger

logger = get_logger(__name__)


class LightGBMModel:
    """
    LightGBM regression model wrapper.
    """

    def __init__(
        self,
        *,
        n_estimators: int = 500,
        learning_rate: float = 0.05,
        max_depth: int = -1,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        random_state: int = SEED,
    ) -> None:

        self.model = LGBMRegressor(
            objective="regression",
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

        logger.info("Training LightGBM model...")

        self.model.fit(
            X_train,
            y_train,
        )

        logger.info("LightGBM training completed.")

    # ==========================================================
    # Prediction
    # ==========================================================

    def predict(
        self,
        X: pd.DataFrame,
    ) -> np.ndarray:

        logger.info("Generating LightGBM predictions...")

        predictions = self.model.predict(X)
        
        return np.asarray(predictions)

    # ==========================================================
    # Persistence
    # ==========================================================

    def save(
        self,
        filename: str = "lightgbm.pkl",
    ) -> Path:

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
            "Saved LightGBM model to %s",
            path,
        )

        return path

    @classmethod
    def load(
        cls,
        path: Path,
    ) -> "LightGBMModel":

        instance = cls()

        instance.model = joblib.load(path)

        logger.info(
            "Loaded LightGBM model from %s",
            path,
        )

        return instance

    # ==========================================================
    # Utilities
    # ==========================================================

    @property
    def feature_importances_(self) -> np.ndarray:

        return self.model.feature_importances_