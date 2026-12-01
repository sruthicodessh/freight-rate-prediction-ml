
from src.eda import (
    eda_target,
    eda_categories,
    eda_relationships,
    eda_temporal,
    eda_geography,
)


def main():
    modules = [
        ("Target Analysis", eda_target.main),
        ("Categorical Analysis", eda_categories.main),
        ("Numerical Relationships", eda_relationships.main),
        ("Temporal Analysis", eda_temporal.main),
        ("Geographic Analysis", eda_geography.main),
    ]

    print("\n========== RUNNING COMPLETE EDA PIPELINE ==========")

    for name, run_module in modules:
        print(f"\n\n{'=' * 15} {name} {'=' * 15}")

        try:
            run_module()
            print(f"\n{name}: COMPLETED")

        except Exception as error:
            print(f"\n{name}: FAILED")
            print(f"Error: {error}")
            raise

    print("\n========== ALL EDA MODULES COMPLETED ==========")


if __name__ == "__main__":
    main()
