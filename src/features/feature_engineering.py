
import numpy as np
import pandas as pd


TARGET_COLUMN = "posted_rate"
ID_COLUMN = "load_id"

CATEGORICAL_FEATURES = [
    "pickup",
    "delivery",
    "equipment",
    "lane",
]

NUMERICAL_FEATURES = [
    "distance",
    "weight",
    "market_index",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "weight_missing",
    "weight_invalid",
    "market_index_missing",
    "year",
    "month",
    "day",
    "day_of_week",
    "day_of_year",
    "is_weekend",
    "days_since_start",
]

FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERICAL_FEATURES


def engineer_features(df):
    """
    Apply deterministic feature transformations.

    No statistics are learned from the dataset.
    No validation information is used for fitting.
    """

    required_columns = [
        ID_COLUMN,
        "pickup",
        "delivery",
        "equipment",
        "distance",
        "weight",
        "market_index",
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
        "date",
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    result = df.copy()

    # -------------------------------
    # 1. Date processing
    # -------------------------------

    result["date"] = pd.to_datetime(
        result["date"],
        errors="coerce",
    )

    if result["date"].isna().any():
        raise ValueError("Invalid or missing dates found.")

    result["year"] = result["date"].dt.year
    result["month"] = result["date"].dt.month
    result["day"] = result["date"].dt.day
    result["day_of_week"] = result["date"].dt.dayofweek
    result["day_of_year"] = result["date"].dt.dayofyear

    result["is_weekend"] = (
        result["day_of_week"] >= 5
    ).astype("int8")

    # Fixed reference date: independent of fold boundaries.
    reference_date = pd.Timestamp("2025-01-01")

    result["days_since_start"] = (
        result["date"] - reference_date
    ).dt.days

    # -------------------------------
    # 2. Weight cleaning
    # -------------------------------

    result["weight"] = pd.to_numeric(
        result["weight"],
        errors="coerce",
    )

    result["weight_missing"] = (
        result["weight"].isna()
    ).astype("int8")

    result["weight_invalid"] = (
        result["weight"] < 0
    ).astype("int8")

    # Negative weights are invalid.
    result.loc[
        result["weight"] < 0,
        "weight",
    ] = np.nan

    # -------------------------------
    # 3. Market index
    # -------------------------------

    result["market_index"] = pd.to_numeric(
        result["market_index"],
        errors="coerce",
    )

    result["market_index_missing"] = (
        result["market_index"].isna()
    ).astype("int8")

    # -------------------------------
    # 4. Numerical columns
    # -------------------------------

    numerical_columns = [
        "distance",
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
    ]

    for column in numerical_columns:
        result[column] = pd.to_numeric(
            result[column],
            errors="coerce",
        )

    # -------------------------------
    # 5. Categorical columns
    # -------------------------------

    for column in ["pickup", "delivery", "equipment"]:
        result[column] = (
            result[column]
            .astype("string")
            .str.strip()
            .fillna("Unknown")
        )

    # Combined directional route.
    result["lane"] = (
        result["pickup"].astype(str)
        + " -> "
        + result["delivery"].astype(str)
    )

    # -------------------------------
    # 6. Final validation
    # -------------------------------

    if result[ID_COLUMN].isna().any():
        raise ValueError("Missing load IDs found.")

    if result[ID_COLUMN].duplicated().any():
        raise ValueError("Duplicate load IDs found.")

    if not np.isfinite(
        result["days_since_start"]
    ).all():
        raise ValueError("Invalid time features generated.")

    return result


def get_feature_columns():
    return FEATURE_COLUMNS.copy()
