from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
REPORT_DIR = PROJECT_ROOT / "reports" / "phase2"

TRAIN_PATH = DATA_DIR / "train-test.csv"
VALIDATION_PATH = DATA_DIR / "validation.csv"
TEMPLATE_PATH = DATA_DIR / "validation-predictions-template.csv"
DECEMBER_INPUT_PATH = DATA_DIR / "december-chart-inputs.csv"

TARGET_COLUMN = "posted_rate"
ID_COLUMN = "load_id"
DATE_COLUMN = "date"

NUMERIC_COLUMNS = [
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "distance", "weight", "market_index", "quote_signal", "posted_rate"
]

CATEGORICAL_COLUMNS = ["pickup", "delivery", "equipment"]

REQUIRED_TRAIN_COLUMNS = [
    "load_id", "pickup", "delivery", "pickup_lat", "pickup_lon",
    "delivery_lat", "delivery_lon", "distance", "equipment",
    "weight", "date", "market_index", "quote_signal", "posted_rate"
]

REQUIRED_PREDICTION_COLUMNS = [
    "load_id", "pickup", "delivery", "pickup_lat", "pickup_lon",
    "delivery_lat", "delivery_lon", "distance", "equipment",
    "weight", "date", "market_index", "quote_signal"
]
