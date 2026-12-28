"""Quick demo: score one genuine-looking and one fraud-looking transaction.

Run:  python3 -m src.demo
"""

from .api import load_or_train_model
from .predict import predict_transaction

EXAMPLES = [
    ("Normal shopping in Srinagar", {
        "amount": 850, "hour": 14, "merchant_risk": 0.1,
        "distance_km": 5, "txns_last_hour": 1,
        "is_foreign": 0, "device_match": 1,
    }),
    ("Suspicious foreign night transaction", {
        "amount": 45000, "hour": 2, "merchant_risk": 0.9,
        "distance_km": 1200, "txns_last_hour": 8,
        "is_foreign": 1, "device_match": 0,
    }),
]


def main():
    model = load_or_train_model()
    for title, transaction in EXAMPLES:
        result = predict_transaction(model, transaction)
        print(f"\n{title}")
        print(f"  Fraud probability: {result['fraud_probability']}")
        print(f"  Risk: {result['risk']} -> {result['action']}")
        print(f"  Reasons: {', '.join(result['reasons'])}")


if __name__ == "__main__":
    main()
