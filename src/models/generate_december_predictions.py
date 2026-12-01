
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features.feature_engineering import engineer_features

ARTIFACT_DIR = Path("artifacts")
INPUT_PATH = Path("data/december-chart-inputs.csv")


def main():
    print("\n========== GENERATING DECEMBER PREDICTIONS ==========")

    model = joblib.load(ARTIFACT_DIR / "final_lightgbm_log_model.pkl")
    preprocessor = joblib.load(ARTIFACT_DIR / "final_preprocessor.pkl")
    feature_columns = joblib.load(ARTIFACT_DIR / "final_feature_columns.pkl")

    df = pd.read_csv(INPUT_PATH)

    required = [
        "pickup", "delivery", "distance",
        "equipment", "weight", "date"
    ]

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    
    if "load_id" not in df.columns:
        df["load_id"] = [
            f"DEC-{i:05d}" for i in range(1, len(df) + 1)
            ]

    for col in [
        "market_index",
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
    ]:
        if col not in df.columns:
            df[col] = np.nan

    features = engineer_features(df)
    X = features[feature_columns]
    X_processed = preprocessor.transform(X)

    predictions = np.maximum(model.predict(X_processed), 1e-6)

    df["predicted_rate"] = predictions

    if len(df) != 31:
        raise ValueError(f"Expected 31 rows, found {len(df)}")

    if not np.isfinite(predictions).all():
        raise ValueError("Non-finite predictions found.")

    if (predictions <= 0).any():
        raise ValueError("Non-positive predictions found.")

    expected_columns = [
        "pickup", "delivery", "distance",
        "equipment", "weight", "date", "predicted_rate"
    ]
    df = df[expected_columns]

    df.to_csv(INPUT_PATH, index=False)

    print("December predictions generated successfully.")
    print("Rows:", len(df))
    print("Prediction range:", round(predictions.min(), 2), "to", round(predictions.max(), 2))
    print("Output:", INPUT_PATH)


if __name__ == "__main__":
    main()
