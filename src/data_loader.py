import pandas as pd
from src.config import (
    TRAIN_PATH, VALIDATION_PATH, TEMPLATE_PATH,
    REQUIRED_TRAIN_COLUMNS, REQUIRED_PREDICTION_COLUMNS
)


def read_csv_checked(path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    return pd.read_csv(path)


def validate_columns(df, required_columns, dataset_name):
    missing = sorted(set(required_columns) - set(df.columns))
    if missing:
        raise ValueError(
            f"{dataset_name} is missing required columns: {missing}"
        )


def load_development_data():
    train = read_csv_checked(TRAIN_PATH)
    validate_columns(train, REQUIRED_TRAIN_COLUMNS, "train_test.csv")
    return train


def load_prediction_data():
    validation = read_csv_checked(VALIDATION_PATH)
    template = read_csv_checked(TEMPLATE_PATH)

    validate_columns(
        validation, REQUIRED_PREDICTION_COLUMNS, "validation.csv"
    )
    validate_columns(template, ["load_id", "predicted_rate"],
                     "validation_predictions_template.csv")
    return validation, template
