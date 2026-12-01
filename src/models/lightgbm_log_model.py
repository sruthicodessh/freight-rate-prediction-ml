
import numpy as np

from src.models.lightgbm_model import build_lightgbm_model


class LogTargetLightGBM:

    def __init__(self, use_time_trend=False):
        self.model = build_lightgbm_model(
            use_time_trend=use_time_trend
        )

    def fit(self, X, y):
        if np.any(np.asarray(y) <= 0):
            raise ValueError("All target rates must be positive.")

        self.model.fit(
            X,
            np.log1p(y),
        )

        return self

    def predict(self, X):
        predictions = self.model.predict(X)

        return np.maximum(
            np.expm1(predictions),
            0,
        )
