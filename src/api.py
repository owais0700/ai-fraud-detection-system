"""REST API using only Python's built-in http.server. No Flask needed.

Run:  python3 -m src.api          (http://127.0.0.1:8000)
Then:
  GET  /health
  POST /predict   {"amount": 45000, "hour": 2, "merchant_risk": 0.9,
                   "distance_km": 1200, "txns_last_hour": 8,
                   "is_foreign": 1, "device_match": 0}
"""

import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer

from .data import generate_transactions, to_xy, train_test_split
from .model import LogisticRegression
from .predict import predict_transaction

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "models", "model.json")


def load_or_train_model():
    """Use the saved model; if missing, train a fresh one on synthetic data."""
    if os.path.exists(MODEL_PATH):
        return LogisticRegression.load(MODEL_PATH)
    rows = generate_transactions(n=4000, seed=42)
    train_rows, _ = train_test_split(rows)
    X, y = to_xy(train_rows)
    return LogisticRegression().fit(X, y)


MODEL = None  # loaded when server starts, so tests can inject their own


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send_json(200, {"status": "ok", "model": "logistic-regression"})
        else:
            self._send_json(404, {"error": "not found, try /health or POST /predict"})

    def do_POST(self):
        if self.path != "/predict":
            self._send_json(404, {"error": "not found, try POST /predict"})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            transaction = json.loads(self.rfile.read(length) or b"{}")
            result = predict_transaction(MODEL, transaction)
            self._send_json(200, result)
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
        except Exception:
            self._send_json(400, {"error": "send valid JSON with all 7 fields"})

    def log_message(self, *args):
        pass  # keep terminal clean


def main(port=8000):
    global MODEL
    MODEL = load_or_train_model()
    server = HTTPServer(("127.0.0.1", port), Handler)
    print(f"Fraud detection API running at http://127.0.0.1:{port}")
    print("GET /health   POST /predict   (Ctrl+C to stop)")
    server.serve_forever()


if __name__ == "__main__":
    main()
