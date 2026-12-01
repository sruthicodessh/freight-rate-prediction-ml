
from pathlib import Path

import pandas as pd

from src.data_loader import load_development_data
from src.features.feature_engineering import engineer_features
from src.validation.time_split import generate_time_folds
from src.models.lightgbm_log_model import LogTargetLightGBM
from src.models.lightgbm_model import get_model_features
from src.preprocessing.preprocessor import fit_transform_fold
from src.evaluation.metrics import evaluate_regression, print_metrics


def main():

    print("\n========== LIGHTGBM LOG-TARGET EVALUATION ==========")

    df = load_development_data()
    folds = generate_time_folds(df)

    results = []

    prediction_dir = Path("reports/phase5/log_predictions")
    prediction_dir.mkdir(parents=True, exist_ok=True)

    # Start with the trend feature configuration
    feature_columns = get_model_features(
        use_time_trend=True
    )

    for fold_data in folds:

        fold_number = fold_data["fold"]

        print(f"\nTraining Fold {fold_number}...")

        train_df = engineer_features(fold_data["train"])
        valid_df = engineer_features(fold_data["valid"])

        y_train = train_df["posted_rate"].to_numpy()
        y_valid = valid_df["posted_rate"].to_numpy()

        _, X_train, X_valid = fit_transform_fold(
            train_df,
            valid_df,
            feature_columns=feature_columns,
        )

        model = LogTargetLightGBM(
            use_time_trend=True
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_valid)

        metrics = evaluate_regression(
            y_valid,
            predictions,
        )

        print_metrics(
            metrics,
            model_name="LightGBM_Log_Target",
            fold=fold_number,
        )

        results.append({
            "model": "LightGBM_Log_Target",
            "fold": fold_number,
            "train_records": len(train_df),
            "valid_records": len(valid_df),
            "feature_count": X_train.shape[1],
            **metrics,
        })

        prediction_df = valid_df.copy()
        prediction_df["actual_rate"] = y_valid
        prediction_df["predicted_rate"] = predictions
        prediction_df["absolute_error"] = abs(
            prediction_df["actual_rate"]
            - prediction_df["predicted_rate"]
        )
        prediction_df["model"] = "LightGBM_Log_Target"
        prediction_df["fold"] = fold_number

        prediction_df.to_csv(
            prediction_dir / f"log_target_fold_{fold_number}.csv",
            index=False,
        )

    results_df = pd.DataFrame(results)

    output_path = Path(
        "reports/phase5/lightgbm_log_results.csv"
    )

    results_df.to_csv(output_path, index=False)

    print("\n========== LOG-TARGET RESULTS ==========")
    print(results_df.to_string(index=False))

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    main()
