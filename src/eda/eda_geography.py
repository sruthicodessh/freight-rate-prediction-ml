
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_loader import load_development_data


OUTPUT_DIR = Path("reports/phase3")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EARTH_RADIUS_MILES = 3958.8

REQUIRED_COLUMNS = [
    "pickup",
    "delivery",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "posted_rate",
]


def load_and_validate_data():
    df = load_development_data()

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    numeric_columns = [
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
        "distance",
        "posted_rate",
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["pickup"] = df["pickup"].astype("string").str.strip()
    df["delivery"] = df["delivery"].astype("string").str.strip()

    return df


def haversine_distance(lat1, lon1, lat2, lon2):
    """
    Calculate great-circle distance in miles.
    Inputs are in decimal degrees.
    """

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1

    a = (
        np.sin(delta_lat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(delta_lon / 2) ** 2
    )

    a = np.clip(a, 0, 1)

    return 2 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(a))


def calculate_geographic_distance(df):
    df = df.copy()

    coordinate_columns = [
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
    ]

    valid_coordinates = df[coordinate_columns].notna().all(axis=1)

    # Check coordinate ranges before calculating distances.
    valid_coordinates &= df["pickup_lat"].between(-90, 90)
    valid_coordinates &= df["delivery_lat"].between(-90, 90)
    valid_coordinates &= df["pickup_lon"].between(-180, 180)
    valid_coordinates &= df["delivery_lon"].between(-180, 180)

    df["straight_line_distance"] = np.nan

    df.loc[valid_coordinates, "straight_line_distance"] = (
        haversine_distance(
            df.loc[valid_coordinates, "pickup_lat"],
            df.loc[valid_coordinates, "pickup_lon"],
            df.loc[valid_coordinates, "delivery_lat"],
            df.loc[valid_coordinates, "delivery_lon"],
        )
    )

    return df


def analyze_distance_consistency(df):
    valid = df.dropna(
        subset=["distance", "straight_line_distance"]
    ).copy()

    valid = valid[valid["distance"] > 0].copy()

    valid["distance_ratio"] = (
        valid["distance"] / valid["straight_line_distance"].replace(0, np.nan)
    )

    valid["distance_difference"] = (
        valid["distance"] - valid["straight_line_distance"]
    )

    valid.to_csv(
        OUTPUT_DIR / "geographic_distance_comparison.csv",
        index=False,
    )

    print("\n========== GEOGRAPHIC DISTANCE ANALYSIS ==========")
    print(f"Valid coordinate records: {len(valid)}")

    print("\nDistance ratio summary:")
    print(valid["distance_ratio"].describe().round(3))

    # These are review flags, not confirmed data errors.
    unusual = valid[
        (valid["distance_ratio"] < 1)
        | (valid["distance_ratio"] > 5)
    ].copy()

    unusual.to_csv(
        OUTPUT_DIR / "geographic_distance_flags.csv",
        index=False,
    )

    print("\nUnusual geographic distance records:")
    print(f"Count: {len(unusual)}")

    if not unusual.empty:
        columns = [
            "pickup",
            "delivery",
            "distance",
            "straight_line_distance",
            "distance_ratio",
        ]

        print(
            unusual[columns]
            .sort_values("distance_ratio")
            .head(20)
            .round(3)
            .to_string(index=False)
        )


def analyze_route_statistics(df):
    valid = df.dropna(
        subset=["pickup", "delivery", "distance", "posted_rate"]
    ).copy()

    route_summary = (
        valid.groupby(["pickup", "delivery"])
        .agg(
            record_count=("posted_rate", "size"),
            mean_distance=("distance", "mean"),
            mean_rate=("posted_rate", "mean"),
            median_rate=("posted_rate", "median"),
        )
        .reset_index()
        .sort_values("record_count", ascending=False)
    )

    route_summary.to_csv(
        OUTPUT_DIR / "geographic_route_summary.csv",
        index=False,
    )

    print("\n========== ROUTE SUMMARY ==========")
    print(f"Unique routes: {len(route_summary)}")

    print("\nTop 15 routes by frequency:")
    print(
        route_summary.head(15)
        .round(2)
        .to_string(index=False)
    )


def plot_coordinate_distribution(df):
    pickup = df[
        ["pickup_lon", "pickup_lat"]
    ].dropna()

    delivery = df[
        ["delivery_lon", "delivery_lat"]
    ].dropna()

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.scatter(
        pickup["pickup_lon"],
        pickup["pickup_lat"],
        s=8,
        alpha=0.3,
        label="Pickup",
    )

    ax.scatter(
        delivery["delivery_lon"],
        delivery["delivery_lat"],
        s=8,
        alpha=0.3,
        label="Delivery",
    )

    ax.set_title("Pickup and Delivery Coordinate Distribution")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "coordinate_distribution.png",
        dpi=150,
    )
    plt.close(fig)


def plot_distance_comparison(df):
    valid = df.dropna(
        subset=["distance", "straight_line_distance"]
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.scatter(
        valid["straight_line_distance"],
        valid["distance"],
        alpha=0.3,
        s=10,
    )

    max_value = max(
        valid["straight_line_distance"].max(),
        valid["distance"].max(),
    )

    ax.plot(
        [0, max_value],
        [0, max_value],
        linestyle="--",
        label="Equal distances",
    )

    ax.set_title("Provided Distance vs Straight-Line Distance")
    ax.set_xlabel("Straight-Line Distance (miles)")
    ax.set_ylabel("Provided Distance (miles)")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "provided_vs_straight_distance.png",
        dpi=150,
    )
    plt.close(fig)


def main():
    df = load_and_validate_data()

    print("\n========== GEOGRAPHIC EDA ==========")
    print(f"Records analyzed: {len(df)}")

    df = calculate_geographic_distance(df)

    analyze_distance_consistency(df)
    analyze_route_statistics(df)

    plot_coordinate_distribution(df)
    plot_distance_comparison(df)

    print("\nGeographic analysis completed.")
    print(f"Outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
