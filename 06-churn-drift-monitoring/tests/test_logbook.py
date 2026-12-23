"""Tests for the prediction log: every answer is written down, and a log problem never blocks an answer."""

# json reads the customer back from the log
import json

# sqlite3 opens the log file
import sqlite3

# TestClient sends requests to the app without a real server
from fastapi.testclient import TestClient

from app.main import create_app


def read_log(path):
    """All rows of the log, as a list of tuples."""
    with sqlite3.connect(path) as connection:
        rows = connection.execute(
            "SELECT model_version, churn_probability, send_offer, customer FROM predictions"
        ).fetchall()
    connection.close()
    return rows


def test_every_prediction_is_logged(client, customer, log_file):
    """Two requests give two rows, with the version, the chance, the decision and the customer."""
    # send the same customer twice
    client.post("/predict", json=customer)
    client.post("/predict", json=customer)
    # read the log
    rows = read_log(log_file)
    assert len(rows) == 2
    version, chance, offer, sent = rows[0]
    # the fake model has version 7 and always says 62%, which is above the threshold
    assert (version, chance, offer) == ("7", 0.62, 1)
    # the customer is stored exactly as it was sent
    assert json.loads(sent) == customer


def test_refused_requests_are_not_logged(client, customer, log_file):
    """A request with a bad value gets 422 and never reaches the log."""
    customer["tenure"] = -5
    assert client.post("/predict", json=customer).status_code == 422
    # no file, or an empty table
    assert not log_file.exists() or read_log(log_file) == []


def test_a_broken_log_does_not_block_the_answer(fake_model, customer):
    """If writing the log fails, the customer still gets a prediction."""

    # a logging function that always fails
    def broken_log(*args):
        raise OSError("disk full")

    with TestClient(create_app(loader=lambda: fake_model, log=broken_log)) as client:
        response = client.post("/predict", json=customer)
    # the answer is still sent
    assert response.status_code == 200
    assert response.json()["churn_probability"] == 0.62
