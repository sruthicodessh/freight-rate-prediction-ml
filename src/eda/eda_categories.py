
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from src.data_loader import (
    load_development_data,
    load_prediction_data,
)


OUTPUT_DIR = Path("reports/phase3")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def analyze_city_frequency(df: pd.DataFrame, column: str) -> None:
    """Analyze and save the frequency distribution of a city column."""

    counts = (
        df[column]
        .value_counts(dropna=False)
        .rename_axis(column)
        .reset_index(name="record_count")
    )

    print(f"\nTop 10 {column} values:")
    print(counts.head(10).to_string(index=False))

    counts.to_csv(
        OUTPUT_DIR / f"{column}_frequency.csv",
        index=False,
    )

    # Plot top 15 cities
    plot_data = counts.dropna(subset=[column]).head(15)

    plt.figure(figsize=(11, 6))
    plt.barh(
        plot_data[column].astype(str)[::-1],
        plot_data["record_count"][::-1],
    )
    plt.title(f"Top 15 {column} Frequencies")
    plt.xlabel("Number of Records")
    plt.ylabel(column.replace("_", " ").title())
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{column}_frequency.png",
        dpi=150,
    )
    plt.close()


def analyze_equipment(df: pd.DataFrame) -> None:
    """Analyze equipment distribution."""

    counts = (
        df["equipment"]
        .value_counts(dropna=False)
        .rename_axis("equipment")
        .reset_index(name="record_count")
    )

    print("\nEquipment distribution:")
    print(counts.to_string(index=False))

    counts.to_csv(
        OUTPUT_DIR / "equipment_frequency.csv",
        index=False,
    )

    plt.figure(figsize=(8, 5))
    plt.bar(
        counts["equipment"].astype(str),
        counts["record_count"],
    )
    plt.title("Equipment Distribution")
    plt.xlabel("Equipment")
    plt.ylabel("Number of Records")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "equipment_distribution.png",
        dpi=150,
    )
    plt.close()


def analyze_lanes(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze pickup-delivery lane frequency."""

    lane_counts = (
        df.groupby(
            ["pickup", "delivery"],
            dropna=False,
        )
        .size()
        .reset_index(name="record_count")
        .sort_values("record_count", ascending=False)
    )

    print("\nTotal unique lanes:", len(lane_counts))

    print("\nTop 15 lanes:")
    print(lane_counts.head(15).to_string(index=False))

    print("\nLane frequency summary:")
    print(lane_counts["record_count"].describe().round(2))

    # Rare lanes: fewer than 5 training records
    rare_lanes = lane_counts[
        lane_counts["record_count"] < 5
    ]

    print("\nRare lanes (fewer than 5 records):", len(rare_lanes))

    lane_counts.to_csv(
        OUTPUT_DIR / "lane_frequency.csv",
        index=False,
    )

    rare_lanes.to_csv(
        OUTPUT_DIR / "rare_lanes.csv",
        index=False,
    )

    # Plot top 15 lanes
    top_lanes = lane_counts.head(15).copy()

    top_lanes["lane"] = (
        top_lanes["pickup"].astype(str)
        + " -> "
        + top_lanes["delivery"].astype(str)
    )

    plt.figure(figsize=(12, 6))
    plt.barh(
        top_lanes["lane"][::-1],
        top_lanes["record_count"][::-1],
    )
    plt.title("Top 15 Pickup-Delivery Lanes")
    plt.xlabel("Number of Records")
    plt.ylabel("Lane")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "top_lanes.png",
        dpi=150,
    )
    plt.close()

    return lane_counts


def compare_validation_categories(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
) -> None:
    """Identify categories and lanes unseen during training."""

    print("\n========== VALIDATION CATEGORY CHECK ==========")

    for column in ["pickup", "delivery", "equipment"]:
        train_values = set(train_df[column].dropna().unique())
        validation_values = set(validation_df[column].dropna().unique())

        unseen = validation_values - train_values

        print(f"\n{column}:")
        print("Training categories:", len(train_values))
        print("Validation categories:", len(validation_values))
        print("Unseen validation categories:", sorted(unseen))

    train_lanes = set(
        zip(train_df["pickup"], train_df["delivery"])
    )

    validation_lanes = set(
        zip(validation_df["pickup"], validation_df["delivery"])
    )

    unseen_lanes = validation_lanes - train_lanes

    print("\nUnseen validation lanes:", len(unseen_lanes))

    unseen_lane_df = pd.DataFrame(
        list(unseen_lanes),
        columns=["pickup", "delivery"],
    )

    unseen_lane_df.to_csv(
        OUTPUT_DIR / "unseen_validation_lanes.csv",
        index=False,
    )


def main() -> None:
    train_df = load_development_data()
    validation_df , _ = load_prediction_data()

    print("\n========== CATEGORICAL ANALYSIS ==========")

    print("\nTraining records:", len(train_df))
    print("Validation records:", len(validation_df))

    analyze_city_frequency(train_df, "pickup")
    analyze_city_frequency(train_df, "delivery")
    analyze_equipment(train_df)

    analyze_lanes(train_df)

    compare_validation_categories(
        train_df,
        validation_df,
    )

    print("\nCategorical analysis completed.")
    print(f"Outputs saved in: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
