"""Shared test setup: an API with a fake model, so the tests run anywhere in a second."""

# json reads the example customer
import json

# Path builds file paths
from pathlib import Path

# NumPy makes the same kind of array the real model returns
import numpy as np

# pytest finds the fixtures below by name
import pytest

# TestClient sends requests to the app without starting a real server
from fastapi.testclient import TestClient

# the function that builds the app, and the class that holds a model
from app.logbook import log_prediction
from app.main import create_app
from app.model import LoadedModel


class FakeModel:
    """Behaves like the real pipeline, but always gives a 62% chance of leaving."""

    def __init__(self):
        """Start with no rows seen."""
        # the last table the model received, so tests can look at it
        self.last_rows = None

    def predict_proba(self, rows):
        """One pair of chances per row: 38% stays, 62% leaves."""
        # remember the input
        self.last_rows = rows
        # the same answer for every row, as an array like the real model gives
        return np.array([[0.38, 0.62]] * len(rows))


@pytest.fixture
def fake_model():
    """A fake model with made-up registry facts."""
    return LoadedModel(model=FakeModel(), name="churn-model", version="7", run_id="test-run")


@pytest.fixture
def log_file(tmp_path):
    """A log file in a temporary folder, deleted after the test."""
    return tmp_path / "predictions.db"


@pytest.fixture
def client(fake_model, log_file):
    """An API that uses the fake model and writes its log to the temporary file."""

    # the real logging function, but pointed at the temporary file
    def log(*args):
        log_prediction(*args, path=log_file)

    # the with block runs the start-up code, which "loads" the fake model
    with TestClient(create_app(loader=lambda: fake_model, log=log)) as test_client:
        yield test_client


@pytest.fixture
def customer():
    """The valid example customer, read fresh for every test so changes don't leak between tests."""
    return json.loads((Path(__file__).parents[1] / "examples" / "customer.json").read_text())
