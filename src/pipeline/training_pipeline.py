"""
Training Pipeline.

End-to-end orchestration of the forecasting workflow.
"""

from __future__ import annotations

import json
from pathlib import Path
from re import split

import pandas as pd
import pickle
import numpy as np
from src.config.config import OUTPUT_DIR, PICKLE_DIR

from src.data.loader import DataLoader
from src.data.mapper import DataMapper
from src.data.validator import DataValidator
from src.data.cleaner import DataCleaner

from src.features.feature_engineering import FeatureEngineeringPipeline

from src.dataset.builder import DatasetBuilder
from src.dataset.splitter import TimeSeriesSplitter

from src.forecasting.trainer import ModelTrainer
from src.forecasting.ensemble import WeightedEnsemble

from src.evaluation.metrics import RegressionMetrics

from src.config.config import OUTPUT_DIR

from src.utils.logger import get_logger

logger = get_logger(__name__)


class TrainingPipeline:

    def __init__(self) -> None:

        self.loader = DataLoader()
        self.mapper = DataMapper()
        self.validator = DataValidator()
        self.cleaner = DataCleaner()

        self.feature_engineer = FeatureEngineeringPipeline()

        self.builder = DatasetBuilder()
        self.splitter = TimeSeriesSplitter()

        self.trainer = ModelTrainer()
        self.ensemble = WeightedEnsemble()

    def run(self) -> dict:

        DATASET_DIR = OUTPUT_DIR / "datasets"

        DATASET_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        logger.info("=" * 60)
        logger.info("STARTING TRAINING PIPELINE")
        logger.info("=" * 60)

        # ---------------------------------------------------------
        # Load
        # ---------------------------------------------------------

        datasets = self.loader.run()

        # ---------------------------------------------------------
        # Map
        # ---------------------------------------------------------

        master_df = self.mapper.run(datasets)

        master_df.to_csv(
            DATASET_DIR / "01_master_raw.csv",
            index=False,
        )

        # ---------------------------------------------------------
        # Validate
        # ---------------------------------------------------------

        report = self.validator.run(master_df)

        if not report.passed:
            raise RuntimeError(
                "Dataset validation failed."
            )

        # ---------------------------------------------------------
        # Clean
        # ---------------------------------------------------------

        cleaned_df = self.cleaner.run(master_df)

        cleaned_df.to_csv(DATASET_DIR / "02_master_cleaned.csv", index=False)

        # ---------------------------------------------------------
        # Feature Engineering
        # ---------------------------------------------------------

        feature_df = self.feature_engineer.run(cleaned_df)

        feature_df.to_csv(DATASET_DIR / "03_master_featured.csv", index=False)

        # ---------------------------------------------------------
        # Build Dataset
        # ---------------------------------------------------------

        X, y = self.builder.run(feature_df)

        training_df = X.copy()
        training_df["revenue"] = y

        training_df.to_csv(
            DATASET_DIR / "04_training_dataset.csv",
            index=False,
        )

        # ---------------------------------------------------------
        # Split
        # ---------------------------------------------------------

        split = self.splitter.run(X, y)

        split.X_train.to_csv(
            DATASET_DIR / "X_train.csv",
            index=False,
        )

        split.X_validation.to_csv(
            DATASET_DIR / "X_validation.csv",
            index=False,
        )

        split.X_test.to_csv(
            DATASET_DIR / "X_test.csv",
            index=False,
        )

        split.y_train.to_frame("revenue").to_csv(
            DATASET_DIR / "y_train.csv",
            index=False,
        )

        split.y_validation.to_frame("revenue").to_csv(
            DATASET_DIR / "y_validation.csv",
            index=False,
        )

        split.y_test.to_frame("revenue").to_csv(
            DATASET_DIR / "y_test.csv",
            index=False,
        )

        # ---------------------------------------------------------
        # Train
        # ---------------------------------------------------------

        self.trainer.fit(
            split.X_train,
            split.y_train,
            split.X_validation,
            split.y_validation,
        )

        # ---------------------------------------------------------
        # Validation Metrics
        # ---------------------------------------------------------

        validation_metrics = self.trainer.evaluate(
            split.X_validation,
            split.y_validation,
        )

        # Individual model metrics on the SAME test set as the ensemble
        test_model_metrics = self.trainer.evaluate(
            split.X_test,
            split.y_test,
        )

        # ---------------------------------------------------------
        # Learn Ensemble Weights
        # ---------------------------------------------------------

        # Predictions on validation to train the ensemble weights
        validation_predictions = self.trainer.predict(split.X_validation)

        self.ensemble.fit(
            validation_predictions,
            split.y_validation.values,
        )
        # ---------------------------------------------------------
        # Test Predictions
        # ---------------------------------------------------------

        test_predictions = self.trainer.predict(
            split.X_test,
        )

        ensemble_predictions = self.ensemble.predict(
            test_predictions,
        )

        # ---------------------------------------------------------
        # Ensemble Metrics
        # ---------------------------------------------------------

        ensemble_metrics = RegressionMetrics.evaluate(
            split.y_test,
            ensemble_predictions,
        )

        # ---------------------------------------------------------
        # Save Models
        # ---------------------------------------------------------

        self.trainer.save_models()

        # ---------------------------------------------------------
        # Save Deployable Bundle (pickle/model.pkl)
        # ---------------------------------------------------------

        # Probabilistic interval ratios from validation residuals
        val_ensemble_pred = self.ensemble.predict(validation_predictions)
        val_ensemble_pred = np.clip(val_ensemble_pred, 1e-6, None)
        ratios = split.y_validation.values / val_ensemble_pred

        interval_ratios = {
            "lower": float(np.quantile(ratios, 0.10)),
            "upper": float(np.quantile(ratios, 0.90)),
        }

        bundle = {
            "models": self.trainer.models,          # wrapper objects (carry log_target + predict logic)
            "ensemble": self.ensemble,              # WeightedEnsemble with fitted weights
            "feature_columns": list(split.X_train.columns),
            "interval_ratios": interval_ratios,
        }

        with open(PICKLE_DIR / "model.pkl", "wb") as f:
            pickle.dump(bundle, f)

        logger.info("Saved deployable bundle to %s", PICKLE_DIR / "model.pkl")

        # ---------------------------------------------------------
        # Save Metrics
        # ---------------------------------------------------------

        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        with open(
            OUTPUT_DIR / "metrics.json",
            "w",
        ) as f:

            json.dump(
                {
                    "validation": validation_metrics,
                    "test_models": test_model_metrics,
                    "ensemble": ensemble_metrics,
                },
                f,
                indent=4,
            )

        with open(
            OUTPUT_DIR / "ensemble_weights.json",
            "w",
        ) as f:

            json.dump(
                self.ensemble.weights,
                f,
                indent=4,
            )

        pd.DataFrame(
            {
                "Actual": split.y_test.values,
                "Prediction": ensemble_predictions,
            }
        ).to_csv(
            OUTPUT_DIR / "test_predictions.csv",
            index=False,
        )

        logger.info("=" * 60)
        logger.info("TRAINING COMPLETE")
        logger.info("=" * 60)

        return {
            "validation_metrics": validation_metrics,
            "ensemble_metrics": ensemble_metrics,
            "ensemble_weights": self.ensemble.weights,
            "predictions": ensemble_predictions,
        }