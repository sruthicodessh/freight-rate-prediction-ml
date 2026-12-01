import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.features.feature_engineering import (
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    FEATURE_COLUMNS,
)


def build_preprocessor(feature_columns=None):

    if feature_columns is None:
        feature_columns = FEATURE_COLUMNS

    categorical_columns = [
        col for col in CATEGORICAL_FEATURES
        if col in feature_columns
    ]

    numerical_columns = [
        col for col in NUMERICAL_FEATURES
        if col in feature_columns
    ]

    categorical_pipeline = Pipeline(
        steps=[
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True,
                ),
            )
        ]
    )

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    keep_empty_features=True,
                ),
            )
        ]
    )

    transformers = []

    if categorical_columns:
        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    if numerical_columns:
        transformers.append(
            ("numerical", numerical_pipeline, numerical_columns)
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=1.0,
    )


def fit_transform_fold(
    X_train,
    X_valid,
    feature_columns=None,
):

    if feature_columns is None:
        feature_columns = FEATURE_COLUMNS

    missing_train = [
        col for col in feature_columns
        if col not in X_train.columns
    ]

    missing_valid = [
        col for col in feature_columns
        if col not in X_valid.columns
    ]

    if missing_train or missing_valid:
        raise ValueError(
            f"Missing features. Train: {missing_train}, "
            f"Validation: {missing_valid}"
        )

    X_train_features = X_train[feature_columns].copy()
    X_valid_features = X_valid[feature_columns].copy()

    preprocessor = build_preprocessor(feature_columns)

    X_train_processed = preprocessor.fit_transform(
        X_train_features
    )

    X_valid_processed = preprocessor.transform(
        X_valid_features
    )

    return (
        preprocessor,
        X_train_processed,
        X_valid_processed,
    )
