from pathlib import Path
import argparse

from src.pipeline.inference_pipeline import InferencePipeline


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "data_dir",
        type=Path,
    )

    parser.add_argument(
      "model_path",
      type=Path,
    )

    parser.add_argument(
        "output_file",
        type=Path,
    )

    args = parser.parse_args()

    pipeline = InferencePipeline(
          data_dir=args.data_dir,
          model_path=args.model_path,
          output_path=args.output_file,
      )

    pipeline.run()


if __name__ == "__main__":
    main()