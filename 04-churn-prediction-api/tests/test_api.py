"""Tests for /health and /predict, with valid and invalid requests."""

# pytest runs the same test with different inputs
import pytest

# TestClient and the app builder, for the test without a model
from fastapi.testclient import TestClient

from app.main import create_app


def test_health_reports_the_model(client):
    """A loaded API answers ok and names the model version."""
    # ask the health address
    response = client.get("/health")
    # 200 means success
    assert response.status_code == 200
    # the body names the status and the version
    assert response.json()["status"] == "ok"
    assert response.json()["model"]["version"] == "7"


def test_predict_valid_customer(client, customer):
    """A valid customer gets a chance, a decision and the model version."""
    # send the customer
    response = client.post("/predict", json=customer)
    # success
    assert response.status_code == 200
    # the answer
    body = response.json()
    # the fake model always says 62%
    assert body["churn_probability"] == 0.62
    # 62% is above the threshold, so an offer is sent
    assert body["send_offer"] is True
    # the ID comes back, so the caller can match answers to customers
    assert body["customerID"] == customer["customerID"]
    # every prediction names the model that made it
    assert body["model"] == {"name": "churn-model", "version": "7", "run_id": "test-run"}


def test_the_model_gets_every_raw_column(client, customer, fake_model):
    """The pipeline receives one row with all the raw column names."""
    # send the customer
    client.post("/predict", json=customer)
    # the table the model received
    rows = fake_model.model.last_rows
    # one row, and the same columns that were sent
    assert len(rows) == 1
    assert set(rows.columns) == set(customer)


def test_customer_id_is_optional(client, customer):
    """A customer without an ID still gets a prediction."""
    # remove the ID
    del customer["customerID"]
    # send the rest
    response = client.post("/predict", json=customer)
    # success, with an empty ID
    assert response.status_code == 200
    assert response.json()["customerID"] is None


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("tenure", -1),
        ("tenure", "two"),
        ("MonthlyCharges", 0),
        ("Contract", "Weekly"),
        ("SeniorCitizen", 2),
        ("InternetService", "fiber"),
    ],
)
def test_invalid_values_are_refused(client, customer, field, bad_value):
    """A wrong value gets error 422, and the error names the field."""
    # put the bad value in
    customer[field] = bad_value
    # send it
    response = client.post("/predict", json=customer)
    # 422 means "the request has the wrong content"
    assert response.status_code == 422
    # the error says which field is wrong
    assert field in str(response.json()["detail"])


def test_missing_field_is_refused(client, customer):
    """A request without a required field is refused."""
    # remove the contract
    del customer["Contract"]
    # send the rest
    response = client.post("/predict", json=customer)
    # refused
    assert response.status_code == 422


def test_unknown_field_is_refused(client, customer):
    """A misspelled field is refused instead of being silently ignored."""
    # a typo: "tenur" instead of "tenure"
    customer["tenur"] = 5
    # send it
    response = client.post("/predict", json=customer)
    # refused
    assert response.status_code == 422


def test_without_a_model_the_api_says_so():
    """If the model can't be loaded, the API starts but answers 503."""

    # a loader that fails, like a missing registry
    def broken_loader():
        """Always fails."""
        raise RuntimeError("registry not found")

    # an API with the broken loader
    with TestClient(create_app(loader=broken_loader)) as broken_client:
        # the health check reports the problem
        assert broken_client.get("/health").status_code == 503
        # predictions are refused with the same code
        assert broken_client.post("/predict", json={}).status_code in (422, 503)
