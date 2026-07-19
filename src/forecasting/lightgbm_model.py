"""
LightGBM Forecasting Model

Wrapper around LightGBM regressor for revenue forecasting.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, early_stopping, log_evaluation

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
        n_estimators: int = 2000,
        learning_rate: float = 0.03,
        max_depth: int = -1,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        random_state: int = SEED,
        log_target: bool = True,
        early_stopping_rounds: int = 100,
    ) -> None:

        self.log_target = log_target
        self.early_stopping_rounds = early_stopping_rounds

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
        X_valid: pd.DataFrame | None = None,
        y_valid: pd.Series | None = None,
    ) -> None:

        logger.info("Training LightGBM model...")

        yt = np.log1p(y_train) if self.log_target else y_train

        if X_valid is not None and y_valid is not None:
            yv = np.log1p(y_valid) if self.log_target else y_valid
            self.model.fit(
                X_train,
                yt,
                eval_set=[(X_valid, yv)],
                eval_metric="rmse",
                callbacks=[
                    early_stopping(self.early_stopping_rounds, verbose=False),
                    log_evaluation(0),
                ],
            )
        else:
            self.model.fit(X_train, yt)

        logger.info("LightGBM training completed.")

    # ==========================================================
    # Prediction
    # ==========================================================

    def predict(
        self,
        X: pd.DataFrame,
    ) -> np.ndarray:

        logger.info("Generating LightGBM predictions...")

        pred = self.model.predict(X)
        pred = np.expm1(pred) if self.log_target else pred

        return np.asarray(np.clip(pred, 0, None))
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