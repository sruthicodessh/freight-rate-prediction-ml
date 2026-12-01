import numpy as np
import pandas as pd
from src.data_loader import load_development_data
from src.audit_utils import save_csv, print_section, print_frame


def haversine_miles(lat1, lon1, lat2, lon2):
    radius_miles = 3958.7613
    lat1, lon1, lat2, lon2 = [
        np.radians(values) for values in (lat1, lon1, lat2, lon2)
    ]
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    )
    a = np.clip(a, 0, 1)
    return 2 * radius_miles * np.arcsin(np.sqrt(a))


def run():
    df = load_development_data()
    print_section("DISTANCE AUDIT")

    print(df["distance"].describe(
        percentiles=[.01, .05, .50, .95, .99]
    ).to_string())

    print("\nZero distances:", int(df["distance"].eq(0).sum()))
    print("Negative distances:", int(df["distance"].lt(0).sum()))
    print("Missing distances:", int(df["distance"].isna().sum()))

    result = df.copy()
    result["straight_line_miles"] = haversine_miles(
        result["pickup_lat"], result["pickup_lon"],
        result["delivery_lat"], result["delivery_lon"]
    )
    result["road_to_straight_ratio"] = (
        result["distance"] / result["straight_line_miles"].replace(0, np.nan)
    )

    print("\nDistance ratio summary:")
    print(result["road_to_straight_ratio"].describe(
        percentiles=[.01, .05, .50, .95, .99]
    ).to_string())

    # Ratios below 1 are candidates for review, not automatic errors:
    # units, coordinate precision, and distance definition must be verified.
    suspicious = result[
        (result["road_to_straight_ratio"] < 0.98) |
        (result["road_to_straight_ratio"] > 5)
    ].copy()

    cols = [
        "load_id", "pickup", "delivery",
        "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
        "distance", "straight_line_miles", "road_to_straight_ratio"
    ]
    save_csv(suspicious[cols], "distance_suspicious_records.csv")

    print("\nRecords with ratio < 0.98 or > 5:", len(suspicious))
    print_frame(suspicious[cols])
