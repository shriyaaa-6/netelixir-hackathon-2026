"""
Dataset profiling utilities.
"""

from typing import Dict

import pandas as pd


class DataProfiler:

    @staticmethod
    def profile(df: pd.DataFrame) -> Dict:

        report = {

            "rows": len(df),

            "columns": len(df.columns),

            "column_names": list(df.columns),

            "missing_values": df.isnull().sum().to_dict(),

            "duplicates": int(df.duplicated().sum()),

            "dtypes": df.dtypes.astype(str).to_dict()

        }

        numeric_cols = df.select_dtypes(include="number").columns

        report["numeric_summary"] = (
            df[numeric_cols]
            .describe()
            .transpose()
            .to_dict()
        )

        return report