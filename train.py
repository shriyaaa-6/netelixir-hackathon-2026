from src.pipeline.training_pipeline import TrainingPipeline


def main():

    pipeline = TrainingPipeline()

    results = pipeline.run()

    print("\nValidation Metrics")
    print(results["validation_metrics"])

    print("\nEnsemble Metrics")
    print(results["ensemble_metrics"])


if __name__ == "__main__":
    main()