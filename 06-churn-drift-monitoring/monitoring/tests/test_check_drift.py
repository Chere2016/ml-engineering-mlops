"""Tests for the drift check, with small made-up tables, so they need no real data."""

# json writes customers into the test log
import json

# sqlite3 makes a small log like the API's
import sqlite3

# NumPy makes random test customers
import numpy as np

# pandas makes the tables
import pandas as pd

from check_drift import drift_scores, read_log


def make_customers(count, seed, price_rise=1.0, share_monthly=0.5):
    """Random customers with the three columns the tests need."""
    rng = np.random.default_rng(seed)
    monthly = rng.uniform(20, 120, count) * price_rise
    return pd.DataFrame(
        {
            "MonthlyCharges": monthly.round(2),
            "TotalCharges": (monthly * rng.integers(1, 72, count)).round(2),
            "Contract": np.where(rng.random(count) < share_monthly, "Month-to-month", "Two year"),
        }
    )


def test_same_kind_of_customers_do_not_drift():
    """Two random groups from the same world: no column drifts."""
    _, scores = drift_scores(make_customers(2000, seed=1), make_customers(1000, seed=2))
    assert not scores["drifted"].any()


def test_price_rise_and_contract_change_drift():
    """Prices +30% and more monthly contracts: those columns drift."""
    reference = make_customers(2000, seed=1)
    current = make_customers(1000, seed=2, price_rise=1.3, share_monthly=0.8)
    _, scores = drift_scores(reference, current)
    drifted = set(scores.loc[scores["drifted"], "column"])
    assert {"MonthlyCharges", "Contract"} <= drifted


def test_read_log_takes_the_newest_rows(tmp_path):
    """read_log turns the newest JSON customers of the log into a table, in time order."""
    path = tmp_path / "predictions.db"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE predictions (id INTEGER PRIMARY KEY, customer TEXT)")
        for charge in [10, 20, 30]:
            customer = {
                "customerID": "x",
                "MonthlyCharges": charge,
                "TotalCharges": charge,
                "Contract": "One year",
            }
            connection.execute("INSERT INTO predictions (customer) VALUES (?)", (json.dumps(customer),))
    connection.close()
    table = read_log(path, last=2)
    # the two newest, oldest first, without the ID column
    assert table["MonthlyCharges"].tolist() == [20, 30]
    assert "customerID" not in table.columns
