"""
Data Loader

Discovers and loads supported advertising platform datasets
from the configured data directory.

Responsibilities
----------------
- Discover CSV files
- Identify supported platforms
- Load datasets into pandas DataFrames
- Return datasets as a dictionary

This module DOES NOT:
- validate data
- rename columns
- clean data
- engineer features
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config.config import DATA_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DataLoader:
    """
    Loads all supported platform datasets.
    """

    # ------------------------------------------------------------------
    # Constructor
    # ------------------------------------------------------------------

    def __init__(self, data_dir: Path = DATA_DIR):

        self.data_dir = Path(data_dir)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> dict[str, pd.DataFrame]:
        """
        Load every supported dataset.

        Returns
        -------
        dict[str, pd.DataFrame]

            Example

            {
                "google": DataFrame,
                "meta": DataFrame,
                "bing": DataFrame
            }
        """

        logger.info("Loading datasets...")

        self._validate_directory()

        csv_files = sorted(self.data_dir.glob("*.csv"))

        if not csv_files:

            raise FileNotFoundError(
                f"No CSV files found inside '{self.data_dir}'."
            )

        datasets: dict[str, pd.DataFrame] = {}

        for file in csv_files:

            platform = self._detect_platform(file)

            if platform in datasets:

                raise ValueError(
                    f"Multiple CSV files detected for platform '{platform}'."
                )

            logger.info(f"Loading {platform.upper()} dataset")

            df = pd.read_csv(file)

            datasets[platform] = df

            logger.info(
                "%s dataset loaded (%d rows × %d columns)",
                platform.upper(),
                df.shape[0],
                df.shape[1],
            )

        logger.info(
            "Successfully loaded %d datasets.",
            len(datasets),
        )

        return datasets

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _validate_directory(self) -> None:
        """
        Validate data directory.
        """

        if not self.data_dir.exists():

            raise FileNotFoundError(
                f"Data directory does not exist: {self.data_dir}"
            )

        if not self.data_dir.is_dir():

            raise NotADirectoryError(
                f"{self.data_dir} is not a directory."
            )

    @staticmethod
    def _detect_platform(file: Path) -> str:
        """
        Detect advertising platform from filename.
        """

        name = file.stem.lower()

        if "google" in name:
            return "google"

        if "meta" in name:
            return "meta"

        if "bing" in name:
            return "bing"

        if "microsoft" in name:
            return "bing"

        raise ValueError(
            f"Unsupported dataset filename: {file.name}"
        )