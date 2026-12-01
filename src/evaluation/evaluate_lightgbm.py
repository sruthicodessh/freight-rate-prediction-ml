
import os
from pathlib import Path

import pandas as pd

from src.data_loader import load_development_data
from src.features.feature_engineering import engineer_features
from src.validation.time_split import generate_time_folds
from src.models.lightgbm_model import (
    build_lightgbm_model,
    get_model_features,
)
from src.preprocessing.preprocessor import fit_transform_fold
from src.evaluation.metrics import (
    evaluate_regression,
    print_metrics,
)


def main():

    print("\n========== LIGHTGBM MODEL EVALUATION ==========")

    df = load_development_data()
    folds = generate_time_folds(df)

    model_configs = [
        {
            "name": "LightGBM_No_Trend",
            "use_time_trend": False,
        },
        {
            "name": "LightGBM_With_Trend",
            "use_time_trend": True,
        },
    ]

    all_results = []

    # Directory for individual validation predictions
    prediction_dir = Path("reports/phase5/predictions")
    prediction_dir.mkdir(parents=True, exist_ok=True)

    for config in model_configs:

        model_name = config["name"]
        use_time_trend = config["use_time_trend"]

        print(f"\n\n{'=' * 55}")
        print(f"MODEL: {model_name}")
        print(f"{'=' * 55}")

        feature_columns = get_model_features(
            use_time_trend=use_time_trend
        )

        for fold_data in folds:

            fold_number = fold_data["fold"]

            print(f"\nTraining Fold {fold_number}...")

            train_df = engineer_features(
                fold_data["train"]
            )

            valid_df = engineer_features(
                fold_data["valid"]
            )

            # Separate target values
            y_train = train_df["posted_rate"].to_numpy()
            y_valid = valid_df["posted_rate"].to_numpy()

            # Fit preprocessing only on training data
            _, X_train, X_valid = fit_transform_fold(
                train_df,
                valid_df,
                feature_columns=feature_columns,
            )

            # Build and train model
            model = build_lightgbm_model(
                use_time_trend=use_time_trend
            )

            model.fit(
                X_train,
                y_train,
            )

            # Generate predictions
            predictions = model.predict(X_valid)

            # Evaluate model
            metrics = evaluate_regression(
                y_valid,
                predictions,
            )

            print_metrics(
                metrics,
                model_name=model_name,
                fold=fold_number,
            )

            all_results.append(
                {
                    "model": model_name,
                    "fold": fold_number,
                    "train_records": len(train_df),
                    "valid_records": len(valid_df),
                    "feature_count": X_train.shape[1],
                    **metrics,
                }
            )

            # Save individual validation predictions
            prediction_df = valid_df.copy()

            prediction_df["actual_rate"] = y_valid
            prediction_df["predicted_rate"] = predictions

            prediction_df["absolute_error"] = (
                prediction_df["actual_rate"]
                - prediction_df["predicted_rate"]
            ).abs()

            prediction_df["model"] = model_name
            prediction_df["fold"] = fold_number

            prediction_path = (
                prediction_dir
                / f"{model_name.lower()}_fold_{fold_number}.csv"
            )

            prediction_df.to_csv(
                prediction_path,
                index=False,
            )

            print(f"Predictions saved: {prediction_path}")

    # Save aggregate evaluation results
    results_df = pd.DataFrame(all_results)

    os.makedirs("reports/phase5", exist_ok=True)

    output_path = "reports/phase5/lightgbm_results.csv"

    results_df.to_csv(
        output_path,
        index=False,
    )

    print("\n\n========== ALL LIGHTGBM RESULTS ==========")

    print(
        results_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print(f"\nResults saved to: {output_path}")

    print("\nLightGBM evaluation completed.")


if __name__ == "__main__":
    main()
