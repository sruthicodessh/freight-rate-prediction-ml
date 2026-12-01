import numpy as np
import pandas as pd
from src.data_loader import load_development_data
from src.audit_utils import save_csv, print_section, print_frame


def run():
    df = load_development_data()
    print_section("POSTED RATE AUDIT")

    print(df["posted_rate"].describe(
        percentiles=[.01, .05, .25, .50, .75, .95, .99]
    ).to_string())

    if (df["posted_rate"] <= 0).any():
        print("\nWARNING: Non-positive target values found:",
              int((df["posted_rate"] <= 0).sum()))

    # Diagnostic only: these peer medians use labeled development data.
    # Do NOT use this output as a prediction feature or automatically
    # correct/exclude targets based on it.
    group_cols = ["pickup", "delivery", "equipment"]
    grouped = df.groupby(group_cols)["posted_rate"]
    stats = grouped.agg(peer_median="median", peer_count="size").reset_index()
    checked = df.merge(stats, on=group_cols, how="left", validate="many_to_one")

    checked["rate_ratio_to_peer_median"] = (
        checked["posted_rate"] / checked["peer_median"]
    )
    checked["log_rate_ratio"] = np.log(
        checked["rate_ratio_to_peer_median"].where(
            checked["rate_ratio_to_peer_median"] > 0
        )
    )

    suspicious = checked[
        (checked["peer_count"] >= 5) &
        (
            (checked["rate_ratio_to_peer_median"] >= 3) |
            (checked["rate_ratio_to_peer_median"] <= 1 / 3)
        )
    ].copy()

    columns = [
        "load_id", "pickup", "delivery", "equipment", "date",
        "distance", "weight", "market_index", "quote_signal",
        "posted_rate", "peer_median", "peer_count",
        "rate_ratio_to_peer_median", "log_rate_ratio"
    ]
    save_csv(
        suspicious[columns].sort_values(
            "rate_ratio_to_peer_median", ascending=False
        ),
        "posted_rate_peer_screen.csv"
    )

    print("\nPeer-screened records:", len(suspicious))
    print("Largest peer ratios:")
    print_frame(
        suspicious.sort_values(
            "rate_ratio_to_peer_median", ascending=False
        )[columns]
    )

    # Save all rows in the exact suspected multiplicative bands for manual
    # inspection; these bands are a screen, not proof of corruption.
    save_csv(
        checked[
            checked["rate_ratio_to_peer_median"].between(3.5, 4.5)
        ][columns],
        "posted_rate_around_4x_peer.csv"
    )
    save_csv(
        checked[
            checked["rate_ratio_to_peer_median"].between(0.20, 0.30)
        ][columns],
        "posted_rate_around_quarter_peer.csv"
    )
