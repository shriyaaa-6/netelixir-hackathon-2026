from src.pipeline.training_pipeline import TrainingPipeline
# from src.forecasting.ensemble import WeightedEnsemble


import json
from pathlib import Path


def main():

    pipeline = TrainingPipeline()

    results = pipeline.run()

    print("\nValidation Metrics")
    print(results["validation_metrics"])

    print("\nEnsemble Metrics")
    print(results["ensemble_metrics"])

    # weights_path = Path("models") / "ensemble_weights.json"

    # with open(weights_path, "w") as f:
    #     json.dump(ensemble.weights, f, indent=4)


if __name__ == "__main__":
    main()