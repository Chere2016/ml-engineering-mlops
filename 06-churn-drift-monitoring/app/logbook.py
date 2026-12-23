"""Write every prediction to a small database file, so we can watch the model later.

WHY
---
After launch, the API answers thousands of customers, and nobody looks at them. If the
customers change (prices go up, new kinds of contracts), the model can get worse without any
error. To notice, we need a record of what came in and what went out. That record is the log.

WHAT IS STORED
--------------
One row per prediction, in the table "predictions" of logs/predictions.db:

    id  logged_at             model_version  churn_probability  send_offer  customer
    1   2026-12-23T10:00:01Z  1              0.2834             1           {"gender": "Male", ...}

- logged_at is the time in UTC, the world time that has no summer or winter change.
- customer holds every field the caller sent, as JSON text, so a new field never needs a new column.

WHAT SQLITE IS
--------------
SQLite is a whole database in one file. It comes with Python (the module sqlite3), needs no
server, and is enough for one API. A bigger company would send the same rows to a shared
database or a data warehouse.

COMMON MISTAKES
---------------
- Logging only the answers: without the inputs you can't see why the answers changed.
- Logging personal data you don't need: here the customer ID is logged as sent; in real life
  check what the law and the company allow.
- Letting a logging error break the prediction: main.py catches it, writes a warning, and
  still answers the customer.
"""

# json turns the customer into text
import json

# os reads settings from environment variables
import os

# sqlite3 is the database in one file, part of Python
import sqlite3

# datetime gives the current time
from datetime import UTC, datetime

# Path builds folder and file paths
from pathlib import Path

# the log file: logs/predictions.db in this lab, unless an environment variable says otherwise
LOG_FILE = Path(
    os.environ.get("PREDICTION_LOG", Path(__file__).resolve().parents[1] / "logs" / "predictions.db")
)

# the table, created the first time
CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    logged_at TEXT NOT NULL,
    model_version TEXT NOT NULL,
    churn_probability REAL NOT NULL,
    send_offer INTEGER NOT NULL,
    customer TEXT NOT NULL
)
"""


def open_log(path=LOG_FILE):
    """Open the log file, creating the folder and the table if they don't exist yet."""
    # the folder must exist before SQLite can create the file
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    # open (or create) the file
    connection = sqlite3.connect(path)
    # make sure the table exists
    connection.execute(CREATE_TABLE)
    return connection


def log_prediction(customer, probability, send_offer, model_version, path=LOG_FILE):
    """Add one row to the log."""
    # the time now, in UTC, written like 2026-12-23T10:00:01Z
    now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    # a short connection for each row: simple, and safe when requests arrive at the same time
    with open_log(path) as connection:
        connection.execute(
            "INSERT INTO predictions (logged_at, model_version, churn_probability, send_offer, customer)"
            " VALUES (?, ?, ?, ?, ?)",
            (now, model_version, probability, int(send_offer), json.dumps(customer)),
        )
    # with ... as connection saves the row; close the file too
    connection.close()
