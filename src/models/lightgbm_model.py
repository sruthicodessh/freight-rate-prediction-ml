from lightgbm import LGBMRegressor


def build_lightgbm_model(use_time_trend=False):

    """
    Build LightGBM regression model.

    Parameters:
        use_time_trend:
            False: Exclude days_since_start.
            True: Include days_since_start.

    Returns:
        Configured LGBMRegressor.
    """

    model = LGBMRegressor(
        objective="regression",
        n_estimators=800,
        learning_rate=0.04,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=30,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )

    return model


def get_model_features(use_time_trend=False):

    """
    Return feature list for the selected model.

    Model A:
        Excludes days_since_start.

    Model B:
        Includes days_since_start.
    """

    from src.features.feature_engineering import FEATURE_COLUMNS

    features = FEATURE_COLUMNS.copy()

    if not use_time_trend and "days_since_start" in features:
        features.remove("days_since_start")

    return features
