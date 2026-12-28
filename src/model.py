"""Logistic regression written from scratch (no ML library needed).

Idea in simple words:
1. Give every feature a weight. Risky features get positive weight.
2. Add them up, pass through sigmoid -> fraud probability.
3. During training, compare prediction with the real label and
   nudge weights a little in the right direction (gradient descent).
Repeat many times and the model learns.
"""

import json
import math


def sigmoid(z):
    """Squash any number into a probability between 0 and 1."""
    if z < -35:
        return 0.0
    if z > 35:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))


class LogisticRegression:
    def __init__(self, learning_rate=0.15, epochs=600, l2=0.001):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2                  # small penalty, stops weights growing too big
        self.weights = []
        self.bias = 0.0
        self.means = []               # for standardising features
        self.stds = []

    # --- feature scaling -------------------------------------------------
    def _fit_scaler(self, X):
        """Amount is in thousands, merchant_risk is 0-1. Scaling puts
        every feature on a similar size so training is stable."""
        n, d = len(X), len(X[0])
        self.means = [sum(row[j] for row in X) / n for j in range(d)]
        self.stds = []
        for j in range(d):
            var = sum((row[j] - self.means[j]) ** 2 for row in X) / n
            self.stds.append(math.sqrt(var) or 1.0)

    def _scale(self, x):
        return [(x[j] - self.means[j]) / self.stds[j] for j in range(len(x))]

    # --- training ---------------------------------------------------------
    def fit(self, X, y):
        self._fit_scaler(X)
        Xs = [self._scale(x) for x in X]
        n, d = len(Xs), len(Xs[0])
        self.weights = [0.0] * d
        self.bias = 0.0

        # Fraud is rare, so a fraud example counts more in training.
        # This is called class weighting. Without it, the model can
        # say "not fraud" always and still look accurate.
        positives = sum(y)
        pos_weight = ((n - positives) / max(positives, 1)) ** 0.5  # sqrt: balance, not overdo

        for _ in range(self.epochs):
            grad_w = [0.0] * d
            grad_b = 0.0
            for x, label in zip(Xs, y):
                p = sigmoid(sum(w * v for w, v in zip(self.weights, x)) + self.bias)
                error = (p - label) * (pos_weight if label == 1 else 1.0)
                for j in range(d):
                    grad_w[j] += error * x[j]
                grad_b += error
            for j in range(d):
                grad = grad_w[j] / n + self.l2 * self.weights[j]
                self.weights[j] -= self.learning_rate * grad
            self.bias -= self.learning_rate * (grad_b / n)
        return self

    # --- prediction -------------------------------------------------------
    def predict_proba_one(self, x):
        xs = self._scale(x)
        return sigmoid(sum(w * v for w, v in zip(self.weights, xs)) + self.bias)

    def predict_proba(self, X):
        return [self.predict_proba_one(x) for x in X]

    def predict(self, X, threshold=0.5):
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]

    # --- save / load ------------------------------------------------------
    def save(self, path):
        with open(path, "w") as f:
            json.dump({
                "weights": self.weights,
                "bias": self.bias,
                "means": self.means,
                "stds": self.stds,
            }, f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            data = json.load(f)
        model = cls()
        model.weights = data["weights"]
        model.bias = data["bias"]
        model.means = data["means"]
        model.stds = data["stds"]
        return model
