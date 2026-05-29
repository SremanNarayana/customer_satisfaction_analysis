import csv
import json
import sqlite3
from pathlib import Path
from typing import Iterable


class AnalyticsStore:
    def __init__(self, db_path: Path, csv_path: Path):
        self.db_path = db_path
        self.csv_path = csv_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._init_db()
        self._init_csv()

    def _init_db(self):
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analytics_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                total_customers INTEGER NOT NULL,
                active_customers INTEGER NOT NULL,
                average_raw_score REAL NOT NULL,
                satisfaction_percent REAL NOT NULL,
                emotion_distribution TEXT NOT NULL,
                alerts TEXT NOT NULL
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS customer_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                track_id INTEGER NOT NULL,
                emotion TEXT NOT NULL,
                confidence REAL NOT NULL,
                score REAL NOT NULL,
                dwell_seconds REAL NOT NULL
            )
            """
        )
        self.conn.commit()

    def _init_csv(self):
        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(
                    [
                        "timestamp",
                        "total_customers",
                        "active_customers",
                        "average_raw_score",
                        "satisfaction_percent",
                        "emotion_distribution",
                        "alerts",
                    ]
                )

    def save_snapshot(self, snapshot: dict, alerts: Iterable[str]):
        alerts_json = json.dumps(list(alerts))
        distribution_json = json.dumps(snapshot["emotion_distribution"])
        self.conn.execute(
            """
            INSERT INTO analytics_events (
                timestamp, total_customers, active_customers, average_raw_score,
                satisfaction_percent, emotion_distribution, alerts
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                snapshot["timestamp"],
                snapshot["total_customers"],
                snapshot["active_customers"],
                snapshot["average_raw_score"],
                snapshot["satisfaction_percent"],
                distribution_json,
                alerts_json,
            ),
        )
        self.conn.commit()

        with self.csv_path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(
                [
                    snapshot["timestamp"],
                    snapshot["total_customers"],
                    snapshot["active_customers"],
                    snapshot["average_raw_score"],
                    snapshot["satisfaction_percent"],
                    distribution_json,
                    alerts_json,
                ]
            )

    def save_customer_event(self, timestamp: str, track_id: int, emotion: str, confidence: float, score: float, dwell: float):
        self.conn.execute(
            """
            INSERT INTO customer_events (timestamp, track_id, emotion, confidence, score, dwell_seconds)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (timestamp, track_id, emotion, confidence, score, dwell),
        )
        self.conn.commit()

    def close(self):
        self.conn.close()
