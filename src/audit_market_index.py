import pandas as pd
from src.data_loader import load_development_data
from src.audit_utils import save_csv, print_section, add_month_column


def run():
    df = load_development_data()
    df["market_index_missing"] = df["market_index"].isna()

    print_section("MARKET INDEX AUDIT")
    print("Missing:", int(df["market_index_missing"].sum()))
    print("Missing percentage:",
          round(df["market_index_missing"].mean() * 100, 3), "%")
    print("\nOverall statistics:")
    print(df["market_index"].describe().to_string())

    by_equipment = (
        df.groupby("equipment", dropna=False)
          .agg(
              rows=("load_id", "size"),
              missing=("market_index_missing", "sum"),
              missing_rate=("market_index_missing", "mean")
          )
          .reset_index()
    )
    by_equipment["missing_rate_pct"] = (
        by_equipment["missing_rate"] * 100
    )
    save_csv(by_equipment, "market_index_missing_by_equipment.csv")

    df = add_month_column(df)
    by_month = (
        df.groupby("month")
          .agg(
              rows=("load_id", "size"),
              missing=("market_index", lambda x: x.isna().sum())
          )
          .reset_index()
    )
    by_month["missing_rate_pct"] = (
        by_month["missing"] / by_month["rows"] * 100
    )
    save_csv(by_month, "market_index_missing_by_month.csv")

    by_pickup = (
        df.groupby("pickup")
          .agg(
              rows=("load_id", "size"),
              missing=("market_index", lambda x: x.isna().sum())
          )
          .reset_index()
    )
    by_pickup["missing_rate_pct"] = (
        by_pickup["missing"] / by_pickup["rows"] * 100
    )
    save_csv(
        by_pickup.sort_values("missing", ascending=False),
        "market_index_missing_by_pickup.csv"
    )

    comparison = (
        df.groupby("market_index_missing")[
            ["weight", "distance", "posted_rate", "quote_signal"]
        ].median()
        .reset_index()
    )
    save_csv(comparison, "market_index_missing_group_medians.csv")
    print("\nMedian comparison (False = present, True = missing):")
    print(comparison.to_string(index=False))
