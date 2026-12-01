
import numpy as np

from src.data_loader import load_development_data
from src.validation.time_split import generate_time_folds
from src.features.feature_engineering import engineer_features
from src.models.baseline import LaneEquipmentMedianBaseline


def main():

    print("\n========== BASELINE MODEL TEST ==========")

    df = load_development_data()

    folds = generate_time_folds(df)

    for fold_data in folds:

        fold_number = fold_data["fold"]

        train_df = engineer_features(
            fold_data["train"]
        )

        valid_df = engineer_features(
            fold_data["valid"]
        )

        model = LaneEquipmentMedianBaseline()

        model.fit(train_df)

        predictions = model.predict(valid_df)

        actual = valid_df["posted_rate"].to_numpy()

        print(f"\nFold {fold_number}")

        print("Training records:", len(train_df))
        print("Validation records:", len(valid_df))

        print(
            "Predictions generated:",
            len(predictions),
        )

        print(
            "Prediction median:",
            round(float(np.median(predictions)), 2),
        )

        print(
            "Prediction minimum:",
            round(float(np.min(predictions)), 2),
        )

        print(
            "Prediction maximum:",
            round(float(np.max(predictions)), 2),
        )

        print(
            "All predictions finite:",
            bool(np.isfinite(predictions).all()),
        )

        print(
            "All predictions positive:",
            bool((predictions > 0).all()),
        )

        assert len(predictions) == len(valid_df)
        assert np.isfinite(predictions).all()
        assert (predictions > 0).all()

    print("\nBaseline test completed successfully.")


if __name__ == "__main__":
    main()
