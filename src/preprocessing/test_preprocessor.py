
from src.data_loader import (
    load_development_data,
    load_prediction_data,
)

from src.features.feature_engineering import engineer_features

from src.preprocessing.preprocessor import (
    fit_transform_fold,
    transform_prediction_data,
)


def main():

    print("\n========== PREPROCESSOR TEST ==========")

    train_df = load_development_data()
    prediction_df, _ = load_prediction_data()

    train_features = engineer_features(train_df)
    prediction_features = engineer_features(prediction_df)

    # Small test split only.
    # This is a technical preprocessing test, not model validation.
    train_sample = train_features.iloc[:1000].copy()
    valid_sample = train_features.iloc[1000:1200].copy()

    _, X_train, X_valid = fit_transform_fold(
        train_sample,
        valid_sample,
    )

    print("\nTraining matrix shape:", X_train.shape)
    print("Validation matrix shape:", X_valid.shape)

    # Test prediction transformation using the same fitted preprocessor.
    preprocessor, _, _ = fit_transform_fold(
        train_sample,
        valid_sample,
    )

    X_prediction = transform_prediction_data(
        preprocessor,
        prediction_features.iloc[:1000],
    )

    print(
        "Prediction matrix shape:",
        X_prediction.shape,
    )

    print("\nPreprocessor test completed successfully.")


if __name__ == "__main__":
    main()
