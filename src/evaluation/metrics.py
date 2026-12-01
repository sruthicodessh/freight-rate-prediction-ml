
import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


def evaluate_regression(y_true, y_pred):
    """
    Calculate regression evaluation metrics.

    Metrics:
        MAE  - Mean Absolute Error
        RMSE - Root Mean Squared Error
        MAPE - Mean Absolute Percentage Error
        R2   - R-squared score
    """

    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)

    # Validate input lengths.
    if len(y_true) != len(y_pred):
        raise ValueError(
            "Actual and predicted values must have equal lengths."
        )

    if len(y_true) == 0:
        raise ValueError("Cannot evaluate empty predictions.")

    # Validate finite values.
    if not np.isfinite(y_true).all():
        raise ValueError("Actual values contain NaN or infinity.")

    if not np.isfinite(y_pred).all():
        raise ValueError("Predictions contain NaN or infinity.")

    # MAPE is unstable or undefined when actual values are zero.
    if (y_true == 0).any():
        raise ValueError(
            "MAPE cannot be calculated because actual values contain zero."
        )

    mae = mean_absolute_error(y_true, y_pred)

    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)

    mape = np.mean(
        np.abs((y_true - y_pred) / y_true)
    ) * 100

    r2 = r2_score(y_true, y_pred)

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "MAPE": float(mape),
        "R2": float(r2),
    }


def print_metrics(metrics, model_name="Model", fold=None):

    """Print evaluation metrics in a readable format."""

    print("\n" + "=" * 45)

    if fold is not None:
        print(f"{model_name} - Fold {fold}")
    else:
        print(model_name)

    print("=" * 45)

    print(f"MAE:  {metrics['MAE']:.4f}")
    print(f"RMSE: {metrics['RMSE']:.4f}")
    print(f"MAPE: {metrics['MAPE']:.2f}%")
    print(f"R2:   {metrics['R2']:.4f}")

    print("=" * 45)
