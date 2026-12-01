
import numpy as np
import pandas as pd


TARGET_COLUMN = "posted_rate"

LANE_COLUMNS = [
    "pickup",
    "delivery",
]

EQUIPMENT_COLUMN = "equipment"


class LaneEquipmentMedianBaseline:
    """
    Hierarchical median baseline.

    Prediction fallback hierarchy:

    1. Pickup + delivery + equipment median
    2. Pickup + delivery median
    3. Equipment median
    4. Global training median

    All statistics are learned exclusively from fit() data.
    """

    def __init__(self):

        self.lane_equipment_medians = None
        self.lane_medians = None
        self.equipment_medians = None
        self.global_median = None

        self.is_fitted = False

    def _validate_input(self, df, require_target=False):

        required_columns = (
            LANE_COLUMNS + [EQUIPMENT_COLUMN]
        )

        if require_target:
            required_columns.append(TARGET_COLUMN)

        missing = [
            column
            for column in required_columns
            if column not in df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing required columns: {missing}"
            )

    def _prepare_keys(self, df):

        data = df.copy()

        for column in LANE_COLUMNS + [EQUIPMENT_COLUMN]:

            data[column] = (
                data[column]
                .fillna("Unknown")
                .astype(str)
                .str.strip()
            )

        return data

    def fit(self, X, y=None):

        """
        Learn median rates from training data.

        X may contain posted_rate, or y may be supplied separately.
        """

        if y is None:

            self._validate_input(
                X,
                require_target=True,
            )

            data = X.copy()

        else:

            self._validate_input(
                X,
                require_target=False,
            )

            data = X.copy()
            data[TARGET_COLUMN] = np.asarray(y)

        data = self._prepare_keys(data)

        data[TARGET_COLUMN] = pd.to_numeric(
            data[TARGET_COLUMN],
            errors="coerce",
        )

        data = data.dropna(
            subset=[TARGET_COLUMN]
        )

        if data.empty:
            raise ValueError(
                "No valid target values available for fitting."
            )

        if not np.isfinite(
            data[TARGET_COLUMN].to_numpy()
        ).all():
            raise ValueError(
                "Training targets contain infinite values."
            )

        if (data[TARGET_COLUMN] <= 0).any():
            raise ValueError(
                "Training targets must be strictly positive."
            )

        self.global_median = float(
            data[TARGET_COLUMN].median()
        )

        self.lane_equipment_medians = (
            data.groupby(
                LANE_COLUMNS + [EQUIPMENT_COLUMN],
                observed=True,
            )[TARGET_COLUMN]
            .median()
        )

        self.lane_medians = (
            data.groupby(
                LANE_COLUMNS,
                observed=True,
            )[TARGET_COLUMN]
            .median()
        )

        self.equipment_medians = (
            data.groupby(
                EQUIPMENT_COLUMN,
                observed=True,
            )[TARGET_COLUMN]
            .median()
        )

        self.is_fitted = True

        return self

    def predict(self, X):

        if not self.is_fitted:
            raise RuntimeError(
                "Baseline must be fitted before prediction."
            )

        self._validate_input(
            X,
            require_target=False,
        )

        data = self._prepare_keys(X)

        lane_equipment_keys = pd.MultiIndex.from_frame(
            data[
                LANE_COLUMNS + [EQUIPMENT_COLUMN]
            ]
        )

        lane_keys = pd.MultiIndex.from_frame(
            data[LANE_COLUMNS]
        )

        # Level 1: lane + equipment
        predictions = pd.Series(
            lane_equipment_keys.map(
                self.lane_equipment_medians
            ),
            index=data.index,
            dtype="float64",
        )

        # Level 2: lane only
        lane_fallback = lane_keys.map(
            self.lane_medians
        )

        predictions = predictions.fillna(
            pd.Series(
                lane_fallback,
                index=data.index,
                dtype="float64",
            )
        )

        # Level 3: equipment only
        equipment_fallback = data[
            EQUIPMENT_COLUMN
        ].map(self.equipment_medians)

        predictions = predictions.fillna(
            equipment_fallback
        )

        # Level 4: global training median
        predictions = predictions.fillna(
            self.global_median
        )

        result = predictions.to_numpy(
            dtype="float64"
        )

        if not np.isfinite(result).all():
            raise ValueError(
                "Baseline generated non-finite predictions."
            )

        if (result <= 0).any():
            raise ValueError(
                "Baseline generated non-positive predictions."
            )

        return result
