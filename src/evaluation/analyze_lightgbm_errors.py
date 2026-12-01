from pathlib import Path

import numpy as np
import pandas as pd


PREDICTION_DIR = Path("reports/phase5/predictions")
OUTPUT_DIR = Path("reports/phase5/error_analysis")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_predictions() -> pd.DataFrame:
    files = sorted(PREDICTION_DIR.glob("*.csv"))

    if not files:
        raise FileNotFoundError(
            "No prediction files found. Run evaluate_lightgbm.py first."
        )

    frames = [pd.read_csv(file) for file in files]

    return pd.concat(frames, ignore_index=True)


def analyze_overall_errors(df: pd.DataFrame) -> None:
    print("\n========== OVERALL ERROR ANALYSIS ==========")

    summary = (
        df.groupby(["model", "fold"])
        .agg(
            records=("actual_rate", "size"),
            MAE=("absolute_error", "mean"),
            median_error=("absolute_error", "median"),
            max_error=("absolute_error", "max"),
        )
        .reset_index()
    )

    print(summary.to_string(index=False))

    summary.to_csv(
        OUTPUT_DIR / "overall_error_summary.csv",
        index=False,
    )


def analyze_by_equipment(df: pd.DataFrame) -> None:
    print("\n========== ERROR BY EQUIPMENT ==========")

    summary = (
        df.groupby(["model", "fold", "equipment"])
        .agg(
            records=("actual_rate", "size"),
            MAE=("absolute_error", "mean"),
            median_error=("absolute_error", "median"),
        )
        .reset_index()
    )

    print(summary.to_string(index=False))

    summary.to_csv(
        OUTPUT_DIR / "equipment_error_summary.csv",
        index=False,
    )


def analyze_by_rate_range(df: pd.DataFrame) -> None:
    print("\n========== ERROR BY ACTUAL RATE RANGE ==========")

    bins = [0, 500, 1000, 1500, 2000, 3000, 5000, np.inf]

    labels = [
        "0-500",
        "500-1000",
        "1000-1500",
        "1500-2000",
        "2000-3000",
        "3000-5000",
        "5000+",
    ]

    df = df.copy()

    df["rate_range"] = pd.cut(
        df["actual_rate"],
        bins=bins,
        labels=labels,
        right=False,
    )

    summary = (
        df.groupby(
            ["model", "fold", "rate_range"],
            observed=False,
        )
        .agg(
            records=("actual_rate", "size"),
            MAE=("absolute_error", "mean"),
        )
        .reset_index()
    )

    print(summary.to_string(index=False))

    summary.to_csv(
        OUTPUT_DIR / "rate_range_error_summary.csv",
        index=False,
    )


def analyze_worst_predictions(df: pd.DataFrame) -> None:
    print("\n========== 20 WORST PREDICTIONS ==========")

    columns = [
        "model",
        "fold",
        "pickup",
        "delivery",
        "equipment",
        "distance",
        "actual_rate",
        "predicted_rate",
        "absolute_error",
    ]

    worst = (
        df.sort_values("absolute_error", ascending=False)
        .groupby(["model", "fold"], group_keys=False)
        .head(20)
    )

    print(worst[columns].to_string(index=False))

    worst[columns].to_csv(
        OUTPUT_DIR / "worst_predictions.csv",
        index=False,
    )


def main() -> None:
    df = load_predictions()

    print("Total prediction records:", len(df))
    print("Models:", df["model"].unique())
    print("Folds:", sorted(df["fold"].unique()))

    analyze_overall_errors(df)
    analyze_by_equipment(df)
    analyze_by_rate_range(df)
    analyze_worst_predictions(df)

    print("\nError analysis completed.")
    print("Reports saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()