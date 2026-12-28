"""Turn one transaction dict into a fraud decision with reasons."""

from .data import FEATURES, transform

# Simple, explainable risk bands on the model probability.
def risk_band(probability):
    if probability >= 0.70:
        return "HIGH", "block and verify with customer"
    if probability >= 0.40:
        return "MEDIUM", "ask for extra verification (OTP)"
    return "LOW", "allow"


def explain(transaction):
    """Human-readable warning signs, so a decision is never a black box."""
    reasons = []
    if transaction["amount"] >= 20000:
        reasons.append("large amount")
    if transaction["merchant_risk"] >= 0.6:
        reasons.append("risky merchant")
    if transaction["distance_km"] >= 500:
        reasons.append("far from home city")
    if transaction["txns_last_hour"] >= 5:
        reasons.append("many transactions in last hour")
    if transaction["is_foreign"]:
        reasons.append("foreign transaction")
    if not transaction["device_match"]:
        reasons.append("unknown device")
    if transaction["hour"] <= 4:
        reasons.append("unusual night hour")
    return reasons or ["no strong warning signs"]


def validate(transaction):
    """Check all features exist and are numbers. Raise ValueError if not."""
    cleaned = {}
    for name in FEATURES:
        if name not in transaction:
            raise ValueError(f"missing field: {name}")
        try:
            cleaned[name] = float(transaction[name])
        except (TypeError, ValueError):
            raise ValueError(f"field {name} must be a number")
    if cleaned["amount"] < 0:
        raise ValueError("amount cannot be negative")
    if not 0 <= cleaned["hour"] <= 23:
        raise ValueError("hour must be between 0 and 23")
    return cleaned


def predict_transaction(model, transaction):
    cleaned = validate(transaction)
    x = transform(cleaned)
    probability = model.predict_proba_one(x)
    band, action = risk_band(probability)
    return {
        "fraud_probability": round(probability, 4),
        "risk": band,
        "action": action,
        "reasons": explain(cleaned),
    }
