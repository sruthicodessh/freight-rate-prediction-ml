
import pandas as pd

from src.data_loader import load_development_data
from src.features.feature_engineering import engineer_features
from src.validation.time_split import generate_time_folds
from src.models.baseline import LaneEquipmentMedianBaseline
from src.evaluation.metrics import (
    evaluate_regression,
    print_metrics,
)


def main():

    print("\n========== BASELINE MODEL EVALUATION ==========")

    df = load_development_data()

    folds = generate_time_folds(df)

    all_results = []

    for fold_data in folds:

        fold_number = fold_data["fold"]

        print(f"\n\nEvaluating Fold {fold_number}")

        train_df = engineer_features(
            fold_data["train"]
        )

        valid_df = engineer_features(
            fold_data["valid"]
        )

        # Separate target from features.
        y_valid = valid_df["posted_rate"].to_numpy()

        # Fit baseline exclusively on fold training data.
        model = LaneEquipmentMedianBaseline()

        model.fit(train_df)

        # Generate validation predictions.
        predictions = model.predict(valid_df)

        # Calculate metrics.
        metrics = evaluate_regression(
            y_valid,
            predictions,
        )

        print_metrics(
            metrics,
            model_name="Lane × Equipment Median Baseline",
            fold=fold_number,
        )

        result = {
            "model": "Lane Equipment Median",
            "fold": fold_number,
            "train_records": len(train_df),
            "valid_records": len(valid_df),
            **metrics,
        }

        all_results.append(result)

    results_df = pd.DataFrame(all_results)

    print("\n\n========== COMBINED FOLD RESULTS ==========")

    print(
        results_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    # Save results.
    output_path = "reports/phase5/baseline_results.csv"

    import os
    os.makedirs("reports/phase5", exist_ok=True)

    results_df.to_csv(
        output_path,
        index=False,
    )

    print(f"\nResults saved to: {output_path}")

    print("\nBaseline evaluation completed.")


if __name__ == "__main__":
    main()
