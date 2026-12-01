
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.data_loader import load_development_data


OUTPUT_DIR = Path("reports/phase3")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_and_validate_data():
    df = load_development_data()

    required_columns = ["date", "posted_rate"]
    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["posted_rate"] = pd.to_numeric(
        df["posted_rate"],
        errors="coerce",
    )

    df = df.dropna(subset=["date", "posted_rate"]).copy()
    df = df[df["posted_rate"] > 0].copy()

    return df


def analyze_monthly_trends(df):
    monthly = (
        df.groupby(df["date"].dt.to_period("M"))["posted_rate"]
        .agg(["count", "mean", "median", "std"])
        .reset_index()
    )

    monthly["month"] = monthly["date"].astype(str)
    monthly = monthly.drop(columns=["date"])

    monthly.to_csv(
        OUTPUT_DIR / "monthly_rate_summary.csv",
        index=False,
    )

    print("\n========== MONTHLY FREIGHT RATE ANALYSIS ==========")
    print(monthly.round(2).to_string(index=False))

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        monthly["month"],
        monthly["mean"],
        marker="o",
        label="Mean rate",
    )

    ax.plot(
        monthly["month"],
        monthly["median"],
        marker="s",
        label="Median rate",
    )

    ax.set_title("Monthly Freight Rate Trends")
    ax.set_xlabel("Month")
    ax.set_ylabel("Posted Rate")
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "monthly_rate_trend.png",
        dpi=150,
    )
    plt.close(fig)


def analyze_weekday_patterns(df):
    weekday_names = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]

    df = df.copy()
    df["weekday"] = df["date"].dt.dayofweek

    weekday = (
        df.groupby("weekday")["posted_rate"]
        .agg(["count", "mean", "median", "std"])
        .reindex(range(7))
        .reset_index()
    )

    weekday["day"] = weekday["weekday"].map(
        dict(enumerate(weekday_names))
    )

    weekday.to_csv(
        OUTPUT_DIR / "weekday_rate_summary.csv",
        index=False,
    )

    print("\n========== WEEKDAY FREIGHT RATE ANALYSIS ==========")
    print(
        weekday[
            ["day", "count", "mean", "median", "std"]
        ].round(2).to_string(index=False)
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        weekday["day"],
        weekday["mean"],
    )

    ax.set_title("Average Freight Rate by Day of Week")
    ax.set_xlabel("Day")
    ax.set_ylabel("Average Posted Rate")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "weekday_rate_trend.png",
        dpi=150,
    )
    plt.close(fig)


def analyze_time_trend(df):
    df = df.copy()

    first_date = df["date"].min()

    df["days_since_start"] = (
        df["date"] - first_date
    ).dt.days

    correlation = df[
        ["days_since_start", "posted_rate"]
    ].corr().iloc[0, 1]

    print("\n========== TIME TREND ANALYSIS ==========")
    print(f"First date: {first_date.date()}")
    print(f"Last date: {df['date'].max().date()}")
    print(
        "Correlation between time and posted rate:",
        round(correlation, 4),
    )

    trend_summary = pd.DataFrame({
        "first_date": [first_date.date()],
        "last_date": [df["date"].max().date()],
        "time_rate_correlation": [correlation],
    })

    trend_summary.to_csv(
        OUTPUT_DIR / "time_trend_summary.csv",
        index=False,
    )


def main():
    df = load_and_validate_data()

    print("\n========== TEMPORAL EDA ==========")
    print(f"Records analyzed: {len(df)}")

    analyze_monthly_trends(df)
    analyze_weekday_patterns(df)
    analyze_time_trend(df)

    print("\nTemporal analysis completed.")
    print(f"Outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
