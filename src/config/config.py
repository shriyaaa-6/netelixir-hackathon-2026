"""
Project Configuration

Central configuration for the Ecommerce Revenue Forecasting project.
All project-wide constants, directories, and settings should be defined here.
"""

from __future__ import annotations

from pathlib import Path

# ==============================================================================
# Project Directories
# ==============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "output"
LOG_DIR = PROJECT_ROOT / "logs"
DEBUG_DIR = PROJECT_ROOT / "debug"
PICKLE_DIR = PROJECT_ROOT / "pickle"

# Automatically create required directories
for directory in (
    DATA_DIR,
    MODEL_DIR,
    OUTPUT_DIR,
    LOG_DIR,
    DEBUG_DIR,
    PICKLE_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# Runtime Configuration
# ==============================================================================

DEBUG = True

SAVE_DEBUG_FILES = True

LOG_LEVEL = "INFO"

RANDOM_STATE = 42

# ==============================================================================
# Forecast Configuration
# ==============================================================================

FORECAST_HORIZONS = (
    30,
    60,
    90,
)

# ==============================================================================
# Standard Dataset Schema (RAW DATA ONLY)
# ==============================================================================

STANDARD_COLUMNS = (
    "date",
    "platform",
    "campaign_name",
    "campaign_type",
    "spend",
    "budget",
    "revenue",
    "clicks",
    "impressions",
    "conversions",
)

# ==============================================================================
# Standard Data Types
# ==============================================================================

STANDARD_DTYPES = {
    "date": "datetime64[ns]",
    "platform": "category",
    "campaign_name": "string",
    "campaign_type": "string",
    "spend": "float64",
    "budget": "float64",
    "revenue": "float64",
    "clicks": "float64",
    "impressions": "float64",
    "conversions": "float64",
}

# ==============================================================================
# Dataset Columns
# ==============================================================================

NUMERIC_COLUMNS = (
    "spend",
    "budget",
    "revenue",
    "clicks",
    "impressions",
    "conversions",
)

TEXT_COLUMNS = (
    "campaign_name",
    "campaign_type",
)

REQUIRED_COLUMNS = (
    "date",
    "platform",
    "spend",
    "revenue",
)

# ==============================================================================
# Dataset Keys
# ==============================================================================

TIME_COLUMN = "date"

TARGET_COLUMN = "revenue"

GROUP_COLUMNS = (
    "platform",
    "campaign_name",
)

SORT_COLUMNS = (
    "date",
    "platform",
    "campaign_name",
)

# ==============================================================================
# Valid Values
# ==============================================================================

VALID_PLATFORMS = (
    "google",
    "meta",
    "bing",
)

# ==============================================================================
# Missing Value Strategy
# ==============================================================================

MISSING_NUMERIC_VALUE = 0.0

MISSING_TEXT_VALUE = "Unknown"

# ==========================================================
# Dataset Split
# ==========================================================

VALIDATION_HORIZON = 30

TEST_HORIZON = 30

# ==============================================================================
# Time Series Feature Engineering
# ==============================================================================

LAG_FEATURES = (
    1,
    3,
    7,
    14,
    28,
)

LAG_COLUMNS = (
    "revenue",
    "spend",
    "clicks",
    "impressions",
    "conversions",
    "ctr",
    "cpc",
    "cpm",
    "roas",
    "conversion_rate",
)

ROLLING_WINDOWS = (
    3,
    7,
    14,
    28,
)

ROLLING_COLUMNS = (
    "revenue",
    "spend",
    "clicks",
    "impressions",
    "conversions",
    "ctr",
    "cpc",
    "cpm",
    "roas",
    "conversion_rate",
)

# ==============================================================================
# Model Configuration
# ==============================================================================

DEFAULT_MODEL = "lightgbm"

SUPPORTED_MODELS = (
    "prophet",
    "xgboost",
    "lightgbm",
    "catboost",
)

# ==============================================================================
# Evaluation Metrics
# ==============================================================================

EVALUATION_METRICS = (
    "MAE",
    "RMSE",
    "MAPE",
)

# ==============================================================================
# Random Seed
# ==============================================================================

SEED = RANDOM_STATE


# Categorical features used by ML models
CATEGORICAL_COLUMNS = (
    "platform",
    "campaign_name",
    "campaign_type",
)

# Encoder strategy
ENCODING_METHOD = "onehot"
# Options:
# "onehot"
# "label"
# "none"


# ==========================================================
# Dataset
# ==========================================================

FEATURE_EXCLUDE_COLUMNS = (
    "date",
)

TARGET_COLUMN = "revenue"

DROP_TARGET_NA = True

DROP_FEATURE_NA = True


LAG_TARGET_FEATURE = "revenue"

REQUIRED_FEATURE_COLUMNS = tuple(
    [f"{LAG_TARGET_FEATURE}_lag_{lag}" for lag in LAG_FEATURES]
    + [
        f"{LAG_TARGET_FEATURE}_rolling_mean_{window}"
        for window in ROLLING_WINDOWS
    ]
)