
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data_loader import load_prediction_data
from src.features.feature_engineering import engineer_features


ARTIFACT_DIR = Path("artifacts")
OUTPUT_PATH = Path("validation_predictions.csv")


def main():
    print("\n========== GENERATING VALIDATION PREDICTIONS ==========")

    # Load validation data and submission template
    validation_df, template_df = load_prediction_data()

    print("Validation records:", len(validation_df))
    print("Template records:", len(template_df))

    # Load trained artifacts
    model = joblib.load(ARTIFACT_DIR / "final_lightgbm_log_model.pkl")
    preprocessor = joblib.load(ARTIFACT_DIR / "final_preprocessor.pkl")
    feature_columns = joblib.load(ARTIFACT_DIR / "final_feature_columns.pkl")

    # Engineer features
    feature_df = engineer_features(validation_df)
    X_validation = feature_df[feature_columns]

    # Transform and predict
    X_processed = preprocessor.transform(X_validation)
    predictions = model.predict(X_processed)

    # Ensure valid, strictly positive predictions
    predictions = np.asarray(predictions, dtype=float)
    predictions = np.maximum(predictions, 1e-6)

    if not np.isfinite(predictions).all():
        raise ValueError("Predictions contain NaN or infinite values.")

    # Match predictions to the submission template by load_id
    prediction_df = pd.DataFrame({
        "load_id": validation_df["load_id"],
        "predicted_rate": predictions
    })

    if prediction_df["load_id"].duplicated().any():
        raise ValueError("Duplicate load_id values found in validation data.")

    if template_df["load_id"].duplicated().any():
        raise ValueError("Duplicate load_id values found in template.")

    submission = template_df[["load_id"]].merge(
        prediction_df,
        on="load_id",
        how="left",
        validate="one_to_one"
    )

    if submission["predicted_rate"].isna().any():
        raise ValueError("Some template load IDs did not receive predictions.")

    if len(submission) != 12000:
        raise ValueError(f"Expected 12000 predictions, got {len(submission)}.")

    if not (submission["predicted_rate"] > 0).all():
        raise ValueError("Predictions must all be positive.")

    # Save exact required columns and order
    submission = submission[["load_id", "predicted_rate"]]
    submission.to_csv(OUTPUT_PATH, index=False)

    print("\nValidation predictions generated successfully.")
    print("Output:", OUTPUT_PATH)
    print("Rows:", len(submission))
    print("Columns:", list(submission.columns))
    print("Prediction range:",
          round(submission["predicted_rate"].min(), 2),
          "to",
          round(submission["predicted_rate"].max(), 2))
    print("\nFirst five predictions:")
    print(submission.head())


if __name__ == "__main__":
    main()
