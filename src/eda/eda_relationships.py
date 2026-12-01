
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.data_loader import load_development_data


OUTPUT_DIR = Path("reports/phase3")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NUMERIC_COLUMNS = [
    "distance",
    "weight",
    "market_index",
    "posted_rate",
]


def load_and_validate_data():
    df = load_development_data()

    missing = [col for col in NUMERIC_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Negative weights are invalid; treat them as missing.
    df.loc[df["weight"] < 0, "weight"] = float("nan")

    # Target must be valid for relationship analysis.
    df = df[
        df["posted_rate"].notna()
        & (df["posted_rate"] > 0)
    ].copy()

    return df


def save_feature_summary(df):
    summary = df[NUMERIC_COLUMNS].describe().T
    summary["missing_count"] = df[NUMERIC_COLUMNS].isna().sum()
    summary["missing_percentage"] = (
        df[NUMERIC_COLUMNS].isna().mean() * 100
    )

    summary.to_csv(OUTPUT_DIR / "numeric_summary.csv")

    print("\n========== NUMERICAL FEATURE SUMMARY ==========")
    print(summary.round(3))


def save_correlation_analysis(df):
    correlation = df[NUMERIC_COLUMNS].corr(method="pearson")

    correlation.to_csv(OUTPUT_DIR / "numeric_correlations.csv")

    print("\n========== PEARSON CORRELATION ==========")
    print(correlation.round(3))

    fig, ax = plt.subplots(figsize=(8, 6))

    image = ax.imshow(
        correlation,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
    )

    ax.set_xticks(range(len(correlation.columns)))
    ax.set_yticks(range(len(correlation.columns)))

    ax.set_xticklabels(
        correlation.columns,
        rotation=30,
        ha="right",
    )
    ax.set_yticklabels(correlation.columns)

    for i in range(len(correlation)):
        for j in range(len(correlation)):
            ax.text(
                j,
                i,
                f"{correlation.iloc[i, j]:.2f}",
                ha="center",
                va="center",
            )

    ax.set_title("Numerical Feature Correlation")
    fig.colorbar(image, ax=ax, label="Pearson correlation")
    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "numeric_correlation.png",
        dpi=150,
    )
    plt.close(fig)


def save_scatterplots(df):
    features = ["distance", "weight", "market_index"]

    # Sample only for plotting; calculations use the full dataset.
    plot_df = df.sample(
        n=min(5000, len(df)),
        random_state=42,
    )

    for feature in features:
        valid = plot_df[[feature, "posted_rate"]].dropna()

        fig, ax = plt.subplots(figsize=(8, 5))

        ax.scatter(
            valid[feature],
            valid["posted_rate"],
            alpha=0.35,
            s=12,
        )

        ax.set_xlabel(feature)
        ax.set_ylabel("posted_rate")
        ax.set_title(f"{feature} vs Posted Rate")
        ax.grid(alpha=0.2)

        fig.tight_layout()
        fig.savefig(
            OUTPUT_DIR / f"{feature}_vs_rate.png",
            dpi=150,
        )
        plt.close(fig)


def main():
    df = load_and_validate_data()

    print("\n========== NUMERICAL RELATIONSHIP ANALYSIS ==========")
    print(f"Records used: {len(df)}")

    save_feature_summary(df)
    save_correlation_analysis(df)
    save_scatterplots(df)

    print("\nNumerical relationship analysis completed.")
    print(f"Outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
