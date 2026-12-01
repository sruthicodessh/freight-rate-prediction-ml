
import numpy as np

from src.evaluation.metrics import (
    evaluate_regression,
    print_metrics,
)


def main():

    print("\n========== METRICS TEST ==========")

    actual = np.array([1000, 2000, 3000, 4000, 5000])

    predicted = np.array([1100, 1900, 3100, 3900, 5200])

    metrics = evaluate_regression(
        actual,
        predicted,
    )

    print_metrics(
        metrics,
        model_name="Sample Predictions",
    )

    print("\nMetrics test completed successfully.")


if __name__ == "__main__":
    main()
