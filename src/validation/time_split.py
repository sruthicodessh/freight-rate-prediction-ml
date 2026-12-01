
import pandas as pd

from src.data_loader import load_development_data


DATE_COLUMN = "date"
TARGET_COLUMN = "posted_rate"

# Chronological validation folds.
FOLD_CONFIGS = [
    {
        "fold": 1,
        "train_end": "2025-06-30",
        "valid_start": "2025-07-01",
        "valid_end": "2025-07-31",
    },
    {
        "fold": 2,
        "train_end": "2025-09-30",
        "valid_start": "2025-10-01",
        "valid_end": "2025-10-31",
    },
]


def prepare_dates(df):
    """Convert date column to datetime and validate it."""

    df = df.copy()

    if DATE_COLUMN not in df.columns:
        raise ValueError(f"Missing required column: {DATE_COLUMN}")

    df[DATE_COLUMN] = pd.to_datetime(
        df[DATE_COLUMN],
        errors="coerce",
    )

    if df[DATE_COLUMN].isna().any():
        raise ValueError("Invalid or missing dates found.")

    return df


def generate_time_folds(df):
    """
    Generate expanding-window chronological folds.

    Fold 1:
        Train: January-June 2025
        Valid: July 2025

    Fold 2:
        Train: January-September 2025
        Valid: October 2025

    Returns:
        List of dictionaries containing fold number,
        training DataFrame, and validation DataFrame.
    """

    df = prepare_dates(df)

    folds = []

    for config in FOLD_CONFIGS:

        train_end = pd.Timestamp(config["train_end"])
        valid_start = pd.Timestamp(config["valid_start"])
        valid_end = pd.Timestamp(config["valid_end"])

        train_df = df[
            df[DATE_COLUMN] <= train_end
        ].copy()

        valid_df = df[
            (df[DATE_COLUMN] >= valid_start)
            & (df[DATE_COLUMN] <= valid_end)
        ].copy()

        if train_df.empty:
            raise ValueError(
                f"Fold {config['fold']}: Training data is empty."
            )

        if valid_df.empty:
            raise ValueError(
                f"Fold {config['fold']}: Validation data is empty."
            )

        if train_df[DATE_COLUMN].max() >= valid_df[DATE_COLUMN].min():
            raise ValueError(
                f"Fold {config['fold']}: "
                "Temporal leakage detected."
            )

        if train_df[TARGET_COLUMN].isna().any():
            raise ValueError(
                f"Fold {config['fold']}: Missing training targets."
            )

        folds.append(
            {
                "fold": config["fold"],
                "train": train_df,
                "valid": valid_df,
            }
        )

    return folds


def print_fold_summary(folds):

    print("\n========== CHRONOLOGICAL FOLD SUMMARY ==========")

    for fold_data in folds:

        train_df = fold_data["train"]
        valid_df = fold_data["valid"]

        print(f"\nFold {fold_data['fold']}")

        print(
            f"Training records:   {len(train_df):,}"
        )
        print(
            f"Validation records: {len(valid_df):,}"
        )

        print(
            "Training period:",
            train_df[DATE_COLUMN].min().date(),
            "to",
            train_df[DATE_COLUMN].max().date(),
        )

        print(
            "Validation period:",
            valid_df[DATE_COLUMN].min().date(),
            "to",
            valid_df[DATE_COLUMN].max().date(),
        )

    print("\nFold generation completed.")


def main():

    df = load_development_data()

    folds = generate_time_folds(df)

    print_fold_summary(folds)


if __name__ == "__main__":
    main()
