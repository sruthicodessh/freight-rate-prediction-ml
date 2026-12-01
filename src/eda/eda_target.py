
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from src.data_loader import load_development_data


OUTPUT_DIR = Path("reports/phase3")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def analyze_target(df: pd.DataFrame) -> None:
    """Analyze posted_rate distribution and potential outliers."""

    print("\n========== TARGET ANALYSIS ==========")

    if "posted_rate" not in df.columns:
        raise ValueError("Missing required column: posted_rate")

    target = pd.to_numeric(
        df["posted_rate"],
        errors="coerce"
    ).dropna()

    if target.empty:
        raise ValueError("posted_rate contains no valid numeric values.")

    # 1. Summary statistics
    print("\nTarget summary:")
    print(target.describe().round(2))

    print("\nAdditional statistics:")
    print(f"Skewness: {target.skew():.3f}")
    print(f"Unique values: {target.nunique()}")

    # 2. IQR outlier analysis
    q1 = target.quantile(0.25)
    q3 = target.quantile(0.75)
    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outliers = target[
        (target < lower_bound) |
        (target > upper_bound)
    ]

    print("\n========== OUTLIER ANALYSIS ==========")
    print(f"IQR lower bound: {lower_bound:.2f}")
    print(f"IQR upper bound: {upper_bound:.2f}")
    print(f"Potential statistical outliers: {len(outliers)}")
    print(
        f"Outlier percentage: "
        f"{len(outliers) / len(target) * 100:.2f}%"
    )

    # 3. Target distribution histogram
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.hist(
        target,
        bins=60,
        edgecolor="black",
        alpha=0.75
    )

    ax.set_title("Posted Rate Distribution")
    ax.set_xlabel("Posted Rate")
    ax.set_ylabel("Frequency")
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "target_distribution.png",
        dpi=150
    )
    plt.close(fig)

    # 4. Target boxplot
    fig, ax = plt.subplots(figsize=(10, 3))

    ax.boxplot(target, vert=False)

    ax.set_title("Posted Rate Boxplot")
    ax.set_xlabel("Posted Rate")

    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "target_boxplot.png",
        dpi=150
    )
    plt.close(fig)

    # 5. Target distribution by equipment
    if "equipment" in df.columns:

        equipment_data = []

        for equipment in sorted(
            df["equipment"].dropna().unique()
        ):
            rates = pd.to_numeric(
                df.loc[
                    df["equipment"] == equipment,
                    "posted_rate"
                ],
                errors="coerce"
            ).dropna()

            if not rates.empty:
                equipment_data.append(
                    (str(equipment), rates.values)
                )

        if equipment_data:
            fig, ax = plt.subplots(figsize=(10, 5))

            ax.boxplot(
                [values for _, values in equipment_data],
                tick_labels=[
                    name for name, _ in equipment_data
                ]
            )

            ax.set_title("Posted Rate by Equipment")
            ax.set_xlabel("Equipment")
            ax.set_ylabel("Posted Rate")

            fig.tight_layout()
            fig.savefig(
                OUTPUT_DIR / "target_by_equipment.png",
                dpi=150
            )
            plt.close(fig)

        print("\nMedian rate by equipment:")
        print(
            df.assign(
                posted_rate=pd.to_numeric(
                    df["posted_rate"],
                    errors="coerce"
                )
            )
            .groupby("equipment")["posted_rate"]
            .median()
            .round(2)
        )

    print("\nTarget analysis completed.")
    print(f"Charts saved in: {OUTPUT_DIR.resolve()}")


def main() -> None:
    df = load_development_data()
    analyze_target(df)


if __name__ == "__main__":
    main()
