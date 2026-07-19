"""
Model Trainer.

Train, predict and save all forecasting models.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.forecasting.catboost_model import CatBoostModel
from src.forecasting.lightgbm_model import LightGBMModel
from src.forecasting.xgboost_model import XGBoostModel
from src.utils.logger import get_logger
from src.evaluation.metrics import RegressionMetrics

logger = get_logger(__name__)


class ModelTrainer:
    """
    Train and manage all forecasting models.
    """

    def __init__(self) -> None:

        self.models = {
            "xgboost": XGBoostModel(),
            "lightgbm": LightGBMModel(),
            "catboost": CatBoostModel(),
        }

    # ==========================================================
    # Training
    # ==========================================================

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> None:
        """
        Train all registered models.
        """

        logger.info("Training %d models...", len(self.models))

        for name, model in self.models.items():

            logger.info("Training %s...", name)

            model.fit(
                X_train,
                y_train,
            )

        logger.info("Model training complete.")

    # ==========================================================
    # Prediction
    # ==========================================================

    def predict(
        self,
        X: pd.DataFrame,
    ) -> dict[str, np.ndarray]:
        """
        Generate predictions from all models.
        """

        predictions = {}

        for name, model in self.models.items():

            predictions[name] = model.predict(X)

        return predictions

    # ==========================================================
    # Save Models
    # ==========================================================

    def save_models(self) -> None:
        """
        Save all trained models.
        """

        logger.info("Saving trained models...")

        for model in self.models.values():
            model.save()

        logger.info("All models saved.")

    # ==========================================================
    # Utilities
    # ==========================================================

    def get_model(
        self,
        name: str,
    ):
        """
        Retrieve a trained model.
        """

        return self.models[name]
    def evaluate(
    self,
    X: pd.DataFrame,
    y: pd.Series,
) -> dict[str, dict[str, float]]:
      """
      Evaluate all trained models.
      """

      predictions = self.predict(X)

      return {
          name: RegressionMetrics.evaluate(y, pred)
          for name, pred in predictions.items()
      }
    
    # def load_models(self) -> None:
    #   """
    #   Load all trained models.
    #   """

    #   logger.info("Loading trained models...")

    #   self.models["xgboost"] = XGBoostModel.load(
    #       Path("models") / "xgboost.pkl"
    #   )

    #   self.models["lightgbm"] = LightGBMModel.load(
    #       Path("models") / "lightgbm.pkl"
    #   )

    #   self.models["catboost"] = CatBoostModel.load(
    #       Path("models") / "catboost.pkl"
    #   )

    #   logger.info("All trained models loaded.")

    def load_models(self, model_dir: Path) -> None:

        logger.info("Loading trained models...")

        self.models["xgboost"] = XGBoostModel.load(
            model_dir / "xgboost.pkl"
        )

        self.models["lightgbm"] = LightGBMModel.load(
            model_dir / "lightgbm.pkl"
        )

        self.models["catboost"] = CatBoostModel.load(
            model_dir / "catboost.pkl"
        )

        logger.info("All trained models loaded.")