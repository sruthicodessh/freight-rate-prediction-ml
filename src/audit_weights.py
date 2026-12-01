import pandas as pd
from src.data_loader import load_development_data
from src.audit_utils import save_csv, print_section, print_frame, add_month_column


def run():
    df = load_development_data()
    missing_mask = df["weight"].isna()
    negative_mask = df["weight"].lt(0)
    zero_mask = df["weight"].eq(0)
    positive_mask = df["weight"].gt(0)

    summary = pd.DataFrame([
        ["total_records", len(df)],
        ["missing_weights", int(missing_mask.sum())],
        ["negative_weights", int(negative_mask.sum())],
        ["zero_weights", int(zero_mask.sum())],
        ["positive_weights", int(positive_mask.sum())],
        ["missing_or_negative", int((missing_mask | negative_mask).sum())],
    ], columns=["check", "count"])

    print_section("WEIGHT AUDIT")
    print(summary.to_string(index=False))

    affected = df.loc[
        missing_mask | negative_mask,
        ["load_id", "pickup", "delivery", "equipment",
         "weight", "distance", "date", "posted_rate"]
    ].copy()
    save_csv(affected, "weight_affected_records.csv")

    negative_by_equipment = (
        df.assign(is_negative=negative_mask)
          .groupby("equipment", dropna=False)["is_negative"]
          .agg(["sum", "count"])
          .reset_index()
    )
    save_csv(negative_by_equipment, "negative_weights_by_equipment.csv")

    by_month = add_month_column(df)
    monthly = (
        by_month.assign(
            is_missing=by_month["weight"].isna(),
            is_negative=by_month["weight"].lt(0)
        )
        .groupby("month")
        .agg(
            total=("load_id", "size"),
            missing=("is_missing", "sum"),
            negative=("is_negative", "sum")
        )
        .reset_index()
    )
    save_csv(monthly, "weight_issues_by_month.csv")

    print("\nAffected examples:")
    print_frame(affected)
