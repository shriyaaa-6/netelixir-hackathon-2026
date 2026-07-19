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

    def __init__(self, *, n_estimators=2000, learning_rate=0.03,
             max_depth=6, subsample=0.8, colsample_bytree=0.8,
             random_state=SEED, log_target=True) -> None:
        self.log_target = log_target
        self.model = XGBRegressor(
            objective="reg:squarederror",
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            random_state=random_state,
            early_stopping_rounds=100,
            eval_metric="rmse",
            n_jobs=-1,
        )

    # ==========================================================
    # Training
    # ==========================================================

    def fit(self, X_train, y_train, X_valid=None, y_valid=None):
        yt = np.log1p(y_train) if self.log_target else y_train
        eval_set = None
        if X_valid is not None:
            yv = np.log1p(y_valid) if self.log_target else y_valid
            eval_set = [(X_valid, yv)]
        self.model.fit(X_train, yt, eval_set=eval_set, verbose=False)

    # ==========================================================
    # Prediction
    # ==========================================================

    def predict(self, X):
        pred = self.model.predict(X)
        return np.expm1(pred) if self.log_target else np.asarray(pred)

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