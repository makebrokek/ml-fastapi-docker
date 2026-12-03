"""Batch prediction pipeline: input_data -> model -> predictions (SQLite)."""
import os
import sqlite3
import time
from datetime import datetime, timezone

import joblib
import pandas as pd

DB_PATH = os.getenv("DB_PATH", "batch.db")
MODEL_PATH = os.getenv("MODEL_PATH", "model.joblib")
INTERVAL_MINUTES = float(os.getenv("INTERVAL_MINUTES", "5"))
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]


def init_db(conn):
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS input_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sepal_length REAL NOT NULL,
            sepal_width REAL NOT NULL,
            petal_length REAL NOT NULL,
            petal_width REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY,
            prediction TEXT NOT NULL,
            prediction_timestamp TEXT NOT NULL,
            FOREIGN KEY (id) REFERENCES input_data(id)
        );
        """
    )


def seed_db(conn):
    """Fill input_data with the Iris dataset if empty."""
    if conn.execute("SELECT COUNT(*) FROM input_data").fetchone()[0]:
        return
    from sklearn.datasets import load_iris

    X = load_iris().data
    conn.executemany(
        "INSERT INTO input_data (sepal_length, sepal_width, petal_length, petal_width) VALUES (?,?,?,?)",
        [tuple(map(float, row)) for row in X],
    )
    conn.commit()
    print(f"Seeded {len(X)} rows into input_data")


def run_batch():
    conn = sqlite3.connect(DB_PATH)
    try:
        init_db(conn)
        seed_db(conn)
        # only rows that have no prediction yet
        df = pd.read_sql_query(
            f"SELECT i.id, {', '.join('i.' + f for f in FEATURES)} FROM input_data i "
            "LEFT JOIN predictions p ON p.id = i.id WHERE p.id IS NULL",
            conn,
        )
        if df.empty:
            print(f"[{datetime.now():%F %T}] No new rows")
            return 0
        artifact = joblib.load(MODEL_PATH)
        model, names = artifact["model"], artifact["target_names"]
        preds = model.predict(df[FEATURES].values)
        ts = datetime.now(timezone.utc).isoformat()
        conn.executemany(
            "INSERT INTO predictions (id, prediction, prediction_timestamp) VALUES (?,?,?)",
            [(int(i), names[int(p)], ts) for i, p in zip(df["id"], preds)],
        )
        conn.commit()
        print(f"[{datetime.now():%F %T}] Wrote {len(df)} predictions")
        return len(df)
    finally:
        conn.close()


def main():
    print(f"Scheduler started: every {INTERVAL_MINUTES} min")
    while True:
        try:
            run_batch()
        except Exception as e:  # keep the scheduler alive
            print(f"Batch failed: {e}")
        time.sleep(INTERVAL_MINUTES * 60)


if __name__ == "__main__":
    import sys

    if "--once" in sys.argv:
        run_batch()
    else:
        main()
