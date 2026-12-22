"""Check that a running API gives the same answers as the original model in MLflow.

WHY
---
Packing the model into a box could change it without any error: a different package
version, a missing file, a wrong setting. So we send real customers to the API and compare
each answer with the original champion model loaded straight from the lab 03 registry.

The same check works for the container on your laptop and for the deployed API on the internet:

    uv run --group export python check_api.py                                 # http://127.0.0.1:8000
    uv run --group export python check_api.py --url https://example.com       # any other address

WHAT IT PRINTS
--------------
How many customers it sent, the biggest difference between the API and MLflow,
and how many send_offer decisions differ. A good result: difference 0.0000, decisions 0.
"""

# argparse reads options such as --url from the command line
import argparse

# json turns one table row into the text the API expects
import json

# os reads settings from environment variables
import os

# time measures how long the answers take
import time

# urllib sends web requests; it comes with Python, so nothing extra is needed
import urllib.request

# Path builds file paths
from pathlib import Path

# MLflow loads the original model, pandas reads the customers
import mlflow
import pandas as pd

# this lab's folder
HERE = Path(__file__).resolve().parent
# the lab 03 registry, as in export_model.py
TRACKING_URI = os.environ.get(
    "MLFLOW_TRACKING_URI", f"sqlite:///{HERE.parent / '03-experiment-tracking-mlflow' / 'mlflow.db'}"
)


def read_customers(path, count, seed):
    """Pick random customers from the raw file and make them look like API requests."""
    # read every column as it is in the file
    table = pd.read_csv(path)
    # the API doesn't take the answer column
    table = table.drop(columns="Churn")
    # TotalCharges is text with blanks for new customers; the API wants a number, 0 for blanks
    table["TotalCharges"] = pd.to_numeric(table["TotalCharges"], errors="coerce").fillna(0.0)
    # a random sample, the same one every time for the same seed
    return table.sample(n=count, random_state=seed)


def ask_api(url, customer):
    """Send one customer to /predict and give back the answer as a dict."""
    # the customer as JSON text, turned into bytes for sending
    body = json.dumps(customer).encode()
    # a POST request with the right content type
    request = urllib.request.Request(
        f"{url}/predict", data=body, headers={"Content-Type": "application/json"}
    )
    # send it, wait at most 30 seconds, and read the JSON answer
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read())


def main():
    """Compare the API with MLflow for a sample of customers."""
    # the options
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="where the API runs")
    parser.add_argument("--data", default=str(HERE / "data" / "telco_churn.csv"), help="the raw CSV")
    parser.add_argument("--count", type=int, default=500, help="how many customers to send")
    parser.add_argument("--seed", type=int, default=42, help="which random customers")
    args = parser.parse_args()
    # remove a slash at the end, so "/predict" can be added safely
    url = args.url.rstrip("/")

    # the customers to send
    customers = read_customers(args.data, args.count, args.seed)
    # the original champion, straight from the registry
    mlflow.set_tracking_uri(TRACKING_URI)
    original = mlflow.sklearn.load_model("models:/churn-model@champion")
    # its chances for all customers at once; the API decides with the exact chance,
    # and only rounds the number it sends back, so we keep both
    exact = original.predict_proba(customers)[:, 1]
    expected = exact.round(4)

    # ask the API, one customer at a time, like real callers would
    start = time.perf_counter()
    answers = [ask_api(url, row) for row in customers.to_dict(orient="records")]
    seconds = time.perf_counter() - start
    # the chances and decisions from the API
    got = pd.Series([answer["churn_probability"] for answer in answers], index=customers.index)
    offers = pd.Series([answer["send_offer"] for answer in answers], index=customers.index)

    # the biggest gap between the API and MLflow
    gap = (got - expected).abs().max()
    # decisions that differ from MLflow's exact chance with the API's own threshold
    threshold = answers[0]["threshold"]
    wrong_offers = int((offers != (exact >= threshold)).sum())
    # the report
    print(f"API:                {url}  (model version {answers[0]['model']['version']})")
    print(
        f"customers sent:     {len(answers)} in {seconds:.1f} s ({1000 * seconds / len(answers):.0f} ms each)"
    )
    print(f"biggest difference: {gap:.4f}")
    print(f"different offers:   {wrong_offers}")
    # a non-zero exit code tells scripts and CI that the check failed
    if gap > 0.0001 or wrong_offers:
        raise SystemExit("the API does not match the original model")
    print("result:             the API matches the original model")


# run main() only when the file is started as a script
if __name__ == "__main__":
    main()
