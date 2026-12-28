# AI Fraud Detection System

**Live demo:** https://owais0700.github.io/ai-fraud-detection-system/

An end-to-end machine-learning system that scores card transactions for fraud risk — data generation, a logistic-regression model **written from scratch**, honest evaluation, and a REST API. **Pure Python standard library: no packages to install.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![ML](https://img.shields.io/badge/ML-Logistic%20Regression%20from%20scratch-orange?style=flat-square)
![API](https://img.shields.io/badge/API-REST%20(http.server)-green?style=flat-square)

> ⚠️ **Honest note:** training data is **synthetic** (generated with a fixed seed in `src/data.py`), not real bank data. Metrics below are real computed results *on that synthetic test set* — they show the pipeline works, not real-world bank performance.

## Features

- **7 transaction features:** amount, hour, merchant risk, distance from home, transactions in last hour, foreign flag, device match
- **Feature engineering:** log-scale for amount/distance, standardisation
- **Class weighting** so rare fraud examples count more during training
- **Explainable decisions:** every prediction returns risk band (LOW / MEDIUM / HIGH), recommended action, and human-readable reasons
- **REST API** with `/health` and `/predict`, input validation with clear errors
- **Unit tests** covering data, model learning, prediction and metrics

## Architecture

```
 transaction JSON
       |
       v
 +-------------+    +------------------+    +-------------------+
 |  validate   | -> | feature transform| -> | logistic regression|
 |  7 fields   |    | log + standardise|    | weights + sigmoid  |
 +-------------+    +------------------+    +-------------------+
                                                      |
                                                      v
                              probability + risk band + action + reasons
```

Training flow: `synthetic data -> train/test split (75/25) -> gradient descent -> evaluate on unseen test set -> save model.json -> API serves it`

## Results (synthetic test set, seed 42)

Trained on 3,000 transactions, tested on 1,000 unseen (100 fraud):

| Metric | Value |
|---|---|
| Accuracy | 0.875 |
| Precision | 0.3874 |
| Recall | 0.43 |
| F1 score | 0.4076 |
| ROC-AUC | 0.8077 |
| Confusion | TP=43, FP=68, TN=832, FN=57 |

Accuracy alone is misleading for fraud (saying "not fraud" always scores 90% here and catches nothing), so precision/recall/F1/ROC-AUC are reported. The precision–recall trade-off can be tuned with the decision threshold.

## Run it

```bash
python3 -m src.train    # train + evaluate, saves models/model.json
python3 -m src.demo     # score a normal vs suspicious transaction
python3 -m src.api      # start API on http://127.0.0.1:8000
python3 -m unittest discover -s tests -v   # run tests
```

## API examples

```bash
curl http://127.0.0.1:8000/health

curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"amount":45000,"hour":2,"merchant_risk":0.9,"distance_km":1200,
       "txns_last_hour":8,"is_foreign":1,"device_match":0}'
```

Response:

```json
{
  "fraud_probability": 0.9997,
  "risk": "HIGH",
  "action": "block and verify with customer",
  "reasons": ["large amount", "risky merchant", "far from home city",
              "many transactions in last hour", "foreign transaction",
              "unknown device", "unusual night hour"]
}
```

## Project structure

```
src/data.py      synthetic data generation + feature transform
src/model.py     logistic regression from scratch (gradient descent)
src/evaluate.py  accuracy, precision, recall, F1, ROC-AUC
src/predict.py   validation, risk bands, explainable reasons
src/train.py     training pipeline, saves model + metrics
src/api.py       REST API (stdlib http.server)
src/demo.py      CLI demo
tests/           unit tests
data/            sample synthetic transactions (CSV)
models/          trained model.json + metrics.json
EXPLAIN.md       interview explanation script
```

## Concepts practised

Logistic regression · gradient descent · sigmoid · feature scaling · log transforms · class imbalance & class weighting · train/test split · precision/recall/F1/ROC-AUC · REST API design · input validation · unit testing

## Future improvements

Real labelled dataset (e.g. Kaggle credit-card fraud) · scikit-learn RandomForest/XGBoost comparison · threshold tuning for bank's cost trade-off · velocity features over longer windows · model monitoring for drift

## Author

**Raja Owais Khan** — completed BSc Artificial Intelligence, now in 4th-year honours, IUST
[LinkedIn](https://www.linkedin.com/in/raja-owais-khan2005) · [GitHub](https://github.com/owais0700)
