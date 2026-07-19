from pprint import pprint

import pandas as pd

from src.data.loader import DataLoader
from src.data.mapper import DataMapper
from src.data.profiler import DataProfiler
from src.data.validator import DataValidator


def main():

    loader = DataLoader()

    datasets = loader.load()

    master_df = pd.DataFrame()

    print("=" * 60)
    print(f"Loaded {len(datasets)} datasets")

    for platform, df in datasets.items():

        print("\n" + "=" * 60)
        print(platform.upper())
        print("=" * 60)

        report = DataProfiler.profile(df)
        pprint(report)

        errors = DataValidator.validate(df)

        if errors:

            print("\nValidation Errors")

            for err in errors:
                print("-", err)

        else:
            print("\nValidation Passed")

        mapped = DataMapper.map_dataset(df, platform)

        master_df = pd.concat(
            [master_df, mapped],
            ignore_index=True
        )

    print("\n" + "=" * 60)
    print("MASTER DATASET")
    print("=" * 60)

    print(master_df.head())

    print("\nShape :", master_df.shape)

    print("\nColumns :")

    print(master_df.columns.tolist())

    master_df.to_csv(
        "output/master_dataset.csv",
        index=False
    )

    print("\nMaster dataset saved to output/master_dataset.csv")


if __name__ == "__main__":
    main()