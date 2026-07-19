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
        iterations: int = 2000,
        learning_rate: float = 0.03,
        depth: int = 6,
        random_state: int = SEED,
        log_target: bool = True,
        early_stopping_rounds: int = 100,
    ) -> None:

        self.log_target = log_target
        self.early_stopping_rounds = early_stopping_rounds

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
        X_valid: pd.DataFrame | None = None,
        y_valid: pd.Series | None = None,
    ) -> None:

        logger.info("Training CatBoost model...")

        yt = np.log1p(y_train) if self.log_target else y_train

        if X_valid is not None and y_valid is not None:
            yv = np.log1p(y_valid) if self.log_target else y_valid
            self.model.fit(
                X_train,
                yt,
                eval_set=(X_valid, yv),
                early_stopping_rounds=self.early_stopping_rounds,
                use_best_model=True,
            )
        else:
            self.model.fit(X_train, yt)

        logger.info("CatBoost training completed.")

    # ==========================================================
    # Prediction
    # ==========================================================

    def predict(
        self,
        X: pd.DataFrame,
    ) -> np.ndarray:

        logger.info("Generating CatBoost predictions...")

        pred = self.model.predict(X)
        pred = np.expm1(pred) if self.log_target else pred

        return np.asarray(np.clip(pred, 0, None))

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