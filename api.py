import json
import sqlite3
from pathlib import Path

from flask import Flask, jsonify

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "outputs" / "cafe_analytics.db"

app = Flask(__name__)


def query_latest():
    if not DB_PATH.exists():
        return None
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM analytics_events ORDER BY id DESC LIMIT 1").fetchone()
    return dict(row) if row else None


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.get("/analytics/latest")
def latest():
    row = query_latest()
    if row is None:
        return jsonify({"message": "No analytics available yet."}), 404
    row["emotion_distribution"] = json.loads(row["emotion_distribution"])
    row["alerts"] = json.loads(row["alerts"])
    return jsonify(row)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=False)
