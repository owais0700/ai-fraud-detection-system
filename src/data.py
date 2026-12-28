"""Synthetic transaction data for learning fraud detection.

IMPORTANT: This is made-up data created with a random seed.
It is NOT real bank data. It only helps us practise the full
machine-learning pipeline: generate -> train -> evaluate -> serve.
"""

import math
import random

# The model uses these 7 features for every transaction.
FEATURES = [
    "amount",           # transaction amount in rupees
    "hour",             # hour of day, 0-23
    "merchant_risk",    # 0 = trusted merchant, 1 = very risky
    "distance_km",      # distance from customer's home city
    "txns_last_hour",   # how many transactions in the last hour
    "is_foreign",       # 1 if foreign transaction, else 0
    "device_match",     # 1 if customer's own device, else 0
]


def _sigmoid(z):
    """Turn any number into a probability between 0 and 1."""
    return 1.0 / (1.0 + math.exp(-z))


def generate_transactions(n=4000, seed=42):
    """Create n synthetic transactions with a fraud label (0/1).

    Fraud is more likely when the amount is high, the merchant is
    risky, the place is far, many transactions happen quickly,
    it is foreign, and the device does not match.
    A little randomness is added, like real life, so the model
    cannot get a perfect score.
    """
    rng = random.Random(seed)
    rows = []

    for _ in range(n):
        amount = round(rng.lognormvariate(7.0, 1.1), 2)      # mostly small, some big
        hour = rng.randint(0, 23)
        merchant_risk = round(rng.betavariate(2, 5), 3)      # mostly low risk
        distance_km = round(rng.expovariate(1 / 80), 1)      # mostly near home
        txns_last_hour = min(rng.poisson(1.2) if hasattr(rng, "poisson") else rng.randint(0, 4), 12)
        is_foreign = 1 if rng.random() < 0.08 else 0
        device_match = 1 if rng.random() < 0.88 else 0

        # Hidden "true risk" score. The model must learn this pattern.
        night = 1 if hour <= 4 else 0
        risk = (
            -5.6
            + 0.55 * math.log10(amount)
            + 3.2 * merchant_risk
            + 0.006 * min(distance_km, 800)
            + 0.55 * txns_last_hour
            + 1.1 * is_foreign
            - 1.8 * device_match
            + 0.7 * night
        )
        fraud = 1 if rng.random() < _sigmoid(risk) else 0

        rows.append({
            "amount": amount,
            "hour": hour,
            "merchant_risk": merchant_risk,
            "distance_km": distance_km,
            "txns_last_hour": txns_last_hour,
            "is_foreign": is_foreign,
            "device_match": device_match,
            "fraud": fraud,
        })

    return rows


def transform(row):
    """Feature engineering: log-scale amount and distance.

    Amounts range from Rs 50 to Rs 1,00,000. On a raw scale the big
    values dominate. log10 makes 100 -> 2, 1000 -> 3, 10000 -> 4,
    which is how money risk actually grows.
    """
    values = []
    for name in FEATURES:
        value = float(row[name])
        if name == "amount":
            value = math.log10(max(value, 1.0))
        elif name == "distance_km":
            value = math.log1p(value)
        values.append(value)
    return values


def to_xy(rows):
    """Split rows into X (feature lists) and y (fraud labels)."""
    X = [transform(row) for row in rows]
    y = [int(row["fraud"]) for row in rows]
    return X, y


def train_test_split(rows, test_ratio=0.25, seed=7):
    """Shuffle once with a fixed seed, then split train/test."""
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    cut = int(len(rows) * (1 - test_ratio))
    return rows[:cut], rows[cut:]
