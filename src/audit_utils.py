from pathlib import Path
import pandas as pd
from src.config import REPORT_DIR


def prepare_report_dir():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)


def save_csv(df, filename):
    prepare_report_dir()
    path = REPORT_DIR / filename
    df.to_csv(path, index=False)
    print(f"Saved: {path}")


def print_section(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def print_frame(df, rows=20):
    if df.empty:
        print("(no records)")
    else:
        print(df.head(rows).to_string(index=False))


def add_month_column(df):
    result = df.copy()
    result["date_parsed"] = pd.to_datetime(
        result["date"], errors="coerce"
    )
    result["month"] = result["date_parsed"].dt.to_period("M").astype(str)
    return result
