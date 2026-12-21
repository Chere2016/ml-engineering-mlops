"""Load test: many simulated users send predictions at the same time."""

# json reads the example customer
import json

# Path builds the file path
from pathlib import Path

# HttpUser is one simulated user, task marks what it does, between sets the waiting time
from locust import HttpUser, between, task

# the example customer every simulated user sends
CUSTOMER = json.loads((Path(__file__).parent / "examples" / "customer.json").read_text())


class ApiUser(HttpUser):
    """A program that keeps asking the API for predictions."""

    # wait 0.1 to 0.5 seconds between two requests, like a busy client
    wait_time = between(0.1, 0.5)

    @task
    def predict(self):
        """Send one customer to /predict."""
        self.client.post("/predict", json=CUSTOMER)
