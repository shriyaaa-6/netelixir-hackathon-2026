from __future__ import annotations

import joblib
from pathlib import Path

import pandas as pd

from src.data.loader import DataLoader
from src.data.mapper import DataMapper
from src.data.cleaner import DataCleaner
from src.features.feature_engineering import FeatureEngineeringPipeline

from src.forecasting.trainer import ModelTrainer
from src.forecasting.ensemble import WeightedEnsemble

from src.config.config import FEATURE_EXCLUDE_COLUMNS


class InferencePipeline:

    def __init__(
        self,
        data_dir: Path,
        model_path: Path,
        output_path: Path,
    ):

        self.data_dir = Path(data_dir)
        self.model_path = Path(model_path)
        self.output_path = Path(output_path)

        self.loader = DataLoader(self.data_dir)
        self.mapper = DataMapper()
        self.cleaner = DataCleaner()
        self.features = FeatureEngineeringPipeline()

        self.trainer = ModelTrainer()
        self.ensemble = WeightedEnsemble()

    def run(self):

        # ----------------------------------------------------
        # Load raw datasets
        # ----------------------------------------------------

        datasets = self.loader.run()

        # ----------------------------------------------------
        # Standardize schema
        # ----------------------------------------------------

        df = self.mapper.run(datasets)

        # ----------------------------------------------------
        # Clean
        # ----------------------------------------------------

        df = self.cleaner.run(df)

        # ----------------------------------------------------
        # Feature Engineering
        # ----------------------------------------------------

        df = self.features.run(df)

        # ----------------------------------------------------
        # Build feature matrix
        # ----------------------------------------------------

        # X = df.drop(
        #     columns=[
        #         c for c in FEATURE_EXCLUDE_COLUMNS
        #         if c in df.columns
        #     ],
        #     errors="ignore",
        # )

        # if "revenue" in X.columns:
        #     X = X.drop(columns="revenue")

        drop_columns = list(FEATURE_EXCLUDE_COLUMNS)

        if "revenue" in df.columns:
            drop_columns.append("revenue")

        X = df.drop(
            columns=drop_columns,
            errors="ignore",
        )

        # ----------------------------------------------------
        # Load trained models
        # ----------------------------------------------------

        # self.trainer.load_models(self.model_dir)

        # ----------------------------------------------------
        # Load ensemble weights
        # ----------------------------------------------------

        # with open(
        #     self.model_dir / "ensemble_weights.json",
        #     "r",
        # ) as f:
        #     self.ensemble.weights = json.load(f)

        # self.ensemble.load_weights(
        #     self.model_dir / "ensemble_weights.json"
        # )

        bundle = joblib.load(self.model_path)

        self.trainer.models = {
            "xgboost": bundle["xgboost"],
            "lightgbm": bundle["lightgbm"],
            "catboost": bundle["catboost"],
        }

        self.ensemble.weights = bundle["weights"]

        # ----------------------------------------------------
        # Predict
        # ----------------------------------------------------

        # predictions = self.ensemble.predict(
        #     self.trainer.models,
        #     X,
        # )

        # result = df.copy()
        # result["predicted_revenue"] = predictions


        # Generate predictions from each model
        predictions = self.trainer.predict(X)

        # Ensemble them
        ensemble_predictions = self.ensemble.predict(predictions)

        result = df.copy()
        result["predicted_revenue"] = ensemble_predictions

        self.output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        result.to_csv(
            self.output_path,
            index=False,
        )

        print(f"Predictions saved to {self.output_path}")