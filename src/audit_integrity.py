import pandas as pd
from src.data_loader import load_development_data, load_prediction_data
from src.audit_utils import save_csv, print_section


def run():
    train = load_development_data()
    validation, template = load_prediction_data()
    print_section("IDENTIFIER, DATE, COORDINATE AND CATEGORY INTEGRITY")

    print("Train duplicate load_id:", int(train["load_id"].duplicated().sum()))
    print("Validation duplicate load_id:",
          int(validation["load_id"].duplicated().sum()))
    print("Train-validation ID overlap:",
          len(set(train["load_id"]) & set(validation["load_id"])))

    print("\nTemplate rows:", len(template))
    print("Validation rows:", len(validation))
    print("Template IDs match validation order:",
          template["load_id"].reset_index(drop=True).equals(
              validation["load_id"].reset_index(drop=True)
          ))

    date_train = pd.to_datetime(train["date"], errors="coerce")
    date_val = pd.to_datetime(validation["date"], errors="coerce")
    print("\nInvalid training dates:", int(date_train.isna().sum()))
    print("Invalid validation dates:", int(date_val.isna().sum()))
    print("Training date range:", date_train.min(), "to", date_train.max())
    print("Validation date range:", date_val.min(), "to", date_val.max())

    coordinate_cols = [
        "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"
    ]
    coordinate_summary = train[coordinate_cols].agg(["min", "max"]).T
    save_csv(coordinate_summary.reset_index(names="column"),
             "coordinate_ranges.csv")

    for col in ["pickup_lat", "delivery_lat"]:
        invalid = ~train[col].between(-90, 90)
        print(f"Invalid {col}:", int(invalid.sum()))

    for col in ["pickup_lon", "delivery_lon"]:
        invalid = ~train[col].between(-180, 180)
        print(f"Invalid {col}:", int(invalid.sum()))

    for col in ["pickup", "delivery", "equipment"]:
        train_values = set(train[col].dropna().astype(str).str.strip())
        val_values = set(validation[col].dropna().astype(str).str.strip())
        print(f"\n{col}: train categories={len(train_values)}, "
              f"validation categories={len(val_values)}")
        print("Validation-only categories:", sorted(val_values - train_values))

    print("\nTraining equipment values:")
    print(train["equipment"].value_counts(dropna=False).to_string())
