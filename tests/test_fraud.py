"""Tests: python3 -m unittest discover -s tests -v"""

import unittest

from src.data import generate_transactions, to_xy, train_test_split
from src.evaluate import evaluate, roc_auc
from src.model import LogisticRegression, sigmoid
from src.predict import predict_transaction, validate


class TestData(unittest.TestCase):
    def test_generation_is_reproducible(self):
        self.assertEqual(generate_transactions(50, seed=1),
                         generate_transactions(50, seed=1))

    def test_fraud_is_minority(self):
        rows = generate_transactions(2000, seed=42)
        fraud_rate = sum(r["fraud"] for r in rows) / len(rows)
        self.assertGreater(fraud_rate, 0.02)
        self.assertLess(fraud_rate, 0.30)


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = generate_transactions(2000, seed=42)
        train, test = train_test_split(rows)
        X_train, y_train = to_xy(train)
        cls.X_test, cls.y_test = to_xy(test)
        cls.model = LogisticRegression(epochs=300).fit(X_train, y_train)

    def test_sigmoid_bounds(self):
        self.assertAlmostEqual(sigmoid(0), 0.5)
        self.assertGreater(sigmoid(10), 0.99)
        self.assertLess(sigmoid(-10), 0.01)

    def test_model_learns_better_than_chance(self):
        scores = self.model.predict_proba(self.X_test)
        self.assertGreater(roc_auc(self.y_test, scores), 0.70)

    def test_probabilities_in_range(self):
        for p in self.model.predict_proba(self.X_test[:50]):
            self.assertGreaterEqual(p, 0.0)
            self.assertLessEqual(p, 1.0)


class TestPredict(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = generate_transactions(2000, seed=42)
        train, _ = train_test_split(rows)
        X, y = to_xy(train)
        cls.model = LogisticRegression(epochs=300).fit(X, y)

    def test_suspicious_scores_higher_than_normal(self):
        normal = {"amount": 850, "hour": 14, "merchant_risk": 0.1,
                  "distance_km": 5, "txns_last_hour": 1,
                  "is_foreign": 0, "device_match": 1}
        suspicious = {"amount": 45000, "hour": 2, "merchant_risk": 0.9,
                      "distance_km": 1200, "txns_last_hour": 8,
                      "is_foreign": 1, "device_match": 0}
        self.assertGreater(
            predict_transaction(self.model, suspicious)["fraud_probability"],
            predict_transaction(self.model, normal)["fraud_probability"],
        )
        self.assertEqual(predict_transaction(self.model, suspicious)["risk"], "HIGH")

    def test_validation_rejects_missing_field(self):
        with self.assertRaises(ValueError):
            validate({"amount": 100})


class TestMetrics(unittest.TestCase):
    def test_perfect_predictions(self):
        metrics = evaluate([0, 0, 1, 1], [0.1, 0.2, 0.9, 0.8])
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["roc_auc"], 1.0)


if __name__ == "__main__":
    unittest.main()
