import numpy as np
import pandas as pd


def clean_known_invalid_features(df):
    """
    Apply only the currently justified deterministic feature correction.

    This function deliberately does NOT:
      - impute missing values;
      - alter posted_rate targets;
      - clip distance or quote_signal;
      - fit encoders/scalers;
      - learn statistics from the full dataset.

    Fit imputers/encoders later on each training fold only.
    """
    result = df.copy()

    if "weight" not in result.columns:
        raise ValueError("Required feature column 'weight' is missing")

    original_weight = pd.to_numeric(
        result["weight"], errors="coerce"
    )

    result["weight_invalid"] = (
        original_weight < 0
    ).astype("int8")

    result["weight"] = original_weight.mask(
        original_weight < 0, np.nan
    )

    result["weight_missing"] = (
        result["weight"].isna()
    ).astype("int8")

    if "market_index" in result.columns:
        result["market_index_missing"] = (
            result["market_index"].isna()
        ).astype("int8")

    return result
