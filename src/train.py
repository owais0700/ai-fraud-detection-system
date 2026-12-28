"""Train the model on synthetic data and print honest metrics.

Run:  python3 -m src.train
"""

import csv
import json
import os

from .data import FEATURES, generate_transactions, to_xy, train_test_split
from .evaluate import evaluate
from .model import LogisticRegression

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    rows = generate_transactions(n=4000, seed=42)
    train_rows, test_rows = train_test_split(rows)
    X_train, y_train = to_xy(train_rows)
    X_test, y_test = to_xy(test_rows)

    model = LogisticRegression(learning_rate=0.15, epochs=600).fit(X_train, y_train)
    scores = model.predict_proba(X_test)
    metrics = evaluate(y_test, scores, threshold=0.5)

    # Save model + metrics + a small sample CSV for inspection.
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
    model.save(os.path.join(ROOT, "models", "model.json"))
    with open(os.path.join(ROOT, "models", "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(ROOT, "data", "sample_transactions.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FEATURES + ["fraud"])
        writer.writeheader()
        writer.writerows(rows[:200])

    print("AI Fraud Detection - training on SYNTHETIC data (seed=42)")
    print(f"Train: {len(train_rows)}  Test: {len(test_rows)}  "
          f"Fraud in test: {metrics['fraud_in_test']}")
    print(f"Accuracy : {metrics['accuracy']}")
    print(f"Precision: {metrics['precision']}  (of flagged, how many were fraud)")
    print(f"Recall   : {metrics['recall']}  (of real fraud, how many we caught)")
    print(f"F1 score : {metrics['f1']}")
    print(f"ROC-AUC  : {metrics['roc_auc']}")
    print(f"Confusion: TP={metrics['tp']} FP={metrics['fp']} "
          f"TN={metrics['tn']} FN={metrics['fn']}")
    print("\nFeature weights (positive = more fraud risk):")
    for name, weight in sorted(zip(FEATURES, model.weights),
                               key=lambda pair: -abs(pair[1])):
        print(f"  {name:16s} {weight:+.3f}")
    print("\nSaved models/model.json and models/metrics.json")
    return metrics


if __name__ == "__main__":
    main()
