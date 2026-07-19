"""
Inference entry point.

Reads data from --data-dir, regenerates features, loads the pickled
model bundle, and writes revenue + ROAS forecasts to --output.

Runs offline with no network access.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.loader import DataLoader
from src.data.mapper import DataMapper
from src.data.cleaner import DataCleaner
from src.features.feature_engineering import FeatureEngineeringPipeline
from src.utils.logger import get_logger

logger = get_logger(__name__)

ID_COLUMNS = ["date", "platform", "campaign_name", "campaign_type", "spend"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate revenue/ROAS forecasts.")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--model", default="./pickle/model.pkl")
    parser.add_argument("--output", default="./output/predictions.csv")
    return parser.parse_args()


def build_features(data_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Reproduce the training feature pipeline for inference.

    Returns
    -------
    (cleaned, featured)
        cleaned : has raw identifier columns (platform, campaign_name, ...)
        featured : encoded feature matrix (identifiers one-hot encoded away)
    """
    datasets = DataLoader(data_dir).run()
    master = DataMapper().run(datasets)
    cleaned = DataCleaner().run(master)
    featured = FeatureEngineeringPipeline().run(cleaned)
    return cleaned, featured


def main() -> None:
    args = parse_args()

    logger.info("Loading model bundle from %s", args.model)
    with open(args.model, "rb") as f:
        bundle = pickle.load(f)

    models = bundle["models"]
    ensemble = bundle["ensemble"]
    feature_columns = bundle["feature_columns"]
    interval = bundle.get("interval_ratios", {"lower": 1.0, "upper": 1.0})

    cleaned, featured = build_features(args.data_dir)

    # Identifiers come from the cleaned frame (encoder drops the raw columns).
    # Align by index because feature engineering re-sorts rows.
    ids = cleaned.loc[featured.index, ID_COLUMNS].reset_index(drop=True)

    # Align features to the exact training schema:
    # - drop unseen campaign one-hots, add missing ones as 0
    # - drop target / date automatically (not in feature_columns)
    X = featured.reindex(columns=feature_columns, fill_value=0)

    # Predict per model, then combine with the learned ensemble weights.
    preds = {name: model.predict(X) for name, model in models.items()}
    revenue = np.clip(ensemble.predict(preds), 0, None)

    out = ids.copy()
    out["predicted_revenue"] = revenue
    out["predicted_roas"] = np.where(
        out["spend"] > 0, out["predicted_revenue"] / out["spend"], np.nan
    )
    out["revenue_p10"] = np.clip(revenue * interval["lower"], 0, None)
    out["revenue_p90"] = np.clip(revenue * interval["upper"], 0, None)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)

    logger.info("Wrote %d predictions to %s", len(out), output_path)


if __name__ == "__main__":
    main()