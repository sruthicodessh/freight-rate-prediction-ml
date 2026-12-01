import pandas as pd
from src.data_loader import load_development_data
from src.audit_utils import save_csv, print_section, print_frame


def run():
    df = load_development_data()
    print_section("QUOTE SIGNAL AUDIT")

    print(df["quote_signal"].describe(
        percentiles=[.01, .05, .25, .50, .75, .95, .99]
    ).to_string())

    print("\nCorrelation with numeric columns:")
    corr_cols = [
        "quote_signal", "posted_rate", "distance",
        "weight", "market_index"
    ]
    print(df[corr_cols].corr(numeric_only=True).to_string())

    low = df["quote_signal"].quantile(0.01)
    high = df["quote_signal"].quantile(0.99)

    extremes = df[
        (df["quote_signal"] < low) |
        (df["quote_signal"] > high)
    ].copy()

    columns = [
        "load_id", "date", "pickup", "delivery", "equipment",
        "distance", "weight", "market_index",
        "quote_signal", "posted_rate"
    ]
    save_csv(extremes[columns], "quote_signal_extreme_records.csv")

    print("\n1st percentile:", low)
    print("99th percentile:", high)
    print("Extreme records:", len(extremes))
    print_frame(extremes[columns])

    # Correlation is descriptive only. It does not establish leakage.
    print(
        "\nIMPORTANT: Confirm from the data documentation whether "
        "quote_signal is available before posted_rate is determined "
        "and whether it is calculated using posted_rate."
    )
