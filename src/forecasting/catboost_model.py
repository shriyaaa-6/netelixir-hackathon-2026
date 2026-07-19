"""
CatBoost Forecasting Model.

Wrapper around CatBoost regressor.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from src.config.config import MODEL_DIR, SEED
from src.utils.logger import get_logger

logger = get_logger(__name__)


class CatBoostModel:
    """
    CatBoost regression model wrapper.
    """

    def __init__(
        self,
        *,
        iterations: int = 500,
        learning_rate: float = 0.05,
        depth: int = 6,
        random_state: int = SEED,
    ) -> None:

        self.model = CatBoostRegressor(
            loss_function="RMSE",
            iterations=iterations,
            learning_rate=learning_rate,
            depth=depth,
            random_seed=random_state,
            verbose=False,
        )

    # ==========================================================
    # Training
    # ==========================================================

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> None:

        logger.info("Training CatBoost model...")

        self.model.fit(
            X_train,
            y_train,
        )

        logger.info("CatBoost training completed.")

    # ==========================================================
    # Prediction
    # ==========================================================

    def predict(
        self,
        X: pd.DataFrame,
    ) -> np.ndarray:

        logger.info("Generating CatBoost predictions...")

        predictions = self.model.predict(X)

        return np.asarray(predictions)

    # ==========================================================
    # Persistence
    # ==========================================================

    def save(
        self,
        filename: str = "catboost.pkl",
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
            "Saved CatBoost model to %s",
            path,
        )

        return path

    @classmethod
    def load(
        cls,
        path: Path,
    ) -> "CatBoostModel":

        instance = cls()

        instance.model = joblib.load(path)

        logger.info(
            "Loaded CatBoost model from %s",
            path,
        )

        return instance

    @property
    def feature_importances_(self) -> np.ndarray:

        return self.model.feature_importances_