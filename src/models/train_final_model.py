
from pathlib import Path
import joblib
import numpy as np

from src.data_loader import load_development_data
from src.features.feature_engineering import engineer_features
from src.models.lightgbm_model import get_model_features
from src.preprocessing.preprocessor import build_preprocessor
from src.models.lightgbm_log_model import LogTargetLightGBM


MODEL_DIR = Path("artifacts")
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("\n========== FINAL MODEL TRAINING ==========")

    # Load all 48,000 development records
    df = load_development_data()

    print("Training records:", len(df))

    # Feature engineering
    feature_df = engineer_features(df)

    y_train = feature_df["posted_rate"].to_numpy()

    if not np.isfinite(y_train).all() or np.any(y_train <= 0):
        raise ValueError("Target contains invalid or non-positive values.")

    # Use the same feature configuration as log-target evaluation
    feature_columns = get_model_features(
        use_time_trend=True
    )

    X_train = feature_df[feature_columns]

    # Fit preprocessing on all development data
    preprocessor = build_preprocessor(
        feature_columns=feature_columns
    )

    X_train_processed = preprocessor.fit_transform(
        X_train
    )

    print("Processed training shape:", X_train_processed.shape)

    # Train final log-target model
    model = LogTargetLightGBM(
        use_time_trend=True
    )

    model.fit(
        X_train_processed,
        y_train,
    )

    # Save model and preprocessor
    joblib.dump(
        model,
        MODEL_DIR / "final_lightgbm_log_model.pkl"
    )

    joblib.dump(
        preprocessor,
        MODEL_DIR / "final_preprocessor.pkl"
    )

    # Save feature column order for inference
    joblib.dump(
        feature_columns,
        MODEL_DIR / "final_feature_columns.pkl"
    )

    print("\nFinal model training completed.")

    print("Saved:")
    print(MODEL_DIR / "final_lightgbm_log_model.pkl")
    print(MODEL_DIR / "final_preprocessor.pkl")
    print(MODEL_DIR / "final_feature_columns.pkl")


if __name__ == "__main__":
    main()
