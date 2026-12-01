from src.audit_weights import run as audit_weights
from src.audit_market_index import run as audit_market_index
from src.audit_rates import run as audit_rates
from src.audit_distance import run as audit_distance
from src.audit_quote_signal import run as audit_quote_signal
from src.audit_integrity import run as audit_integrity


def main():
    print("Starting Phase 2 data-quality audit...")
    audit_weights()
    audit_market_index()
    audit_rates()
    audit_distance()
    audit_quote_signal()
    audit_integrity()
    print("\nPhase 2 audit complete.")
    print("Review CSV outputs in reports/phase2/ before deciding treatments.")


if __name__ == "__main__":
    main()
