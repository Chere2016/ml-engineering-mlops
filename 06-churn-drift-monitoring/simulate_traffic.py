"""Send one simulated week of customers to the running API, one request per customer.

The API logs every request, so after this the log holds that week's customers and answers.
The Churn column is removed first: the API never knows who will leave.

    uv run uvicorn app.main:app --port 8000          # terminal 1: the API
    uv run python simulate_traffic.py --week 1       # terminal 2: a normal week
    uv run python simulate_traffic.py --week 2       # terminal 2: the week after the change
"""

# argparse reads options such as --week from the command line
import argparse

# json turns one customer into the text the API expects
import json

# time measures how long the week took
import time

# urllib sends web requests; it comes with Python
import urllib.request

# pandas reads the week's table
import pandas as pd

from churn import LAB, customers


def send(url, customer):
    """Send one customer to /predict and give back the answer."""
    request = urllib.request.Request(
        f"{url}/predict", data=json.dumps(customer).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read())


def main():
    """Read the week, send every customer, and print a short summary."""
    parser = argparse.ArgumentParser(description="Send one simulated week of customers to the API.")
    parser.add_argument(
        "--week", type=int, choices=[1, 2], required=True, help="1 = normal, 2 = after the change"
    )
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="where the API runs")
    args = parser.parse_args()

    # the week's customers, without the Churn column
    table = customers(pd.read_csv(LAB / "data" / f"week{args.week}.csv"))
    # the API wants a number for TotalCharges; the raw file has blanks for brand-new customers
    table["TotalCharges"] = pd.to_numeric(table["TotalCharges"], errors="coerce").fillna(0.0)
    # send them one by one, like real callers
    start = time.perf_counter()
    answers = [send(args.url.rstrip("/"), row) for row in table.to_dict(orient="records")]
    seconds = time.perf_counter() - start
    # what the model said this week
    chances = [answer["churn_probability"] for answer in answers]
    offers = sum(answer["send_offer"] for answer in answers)
    print(f"week {args.week}: sent {len(answers)} customers in {seconds:.0f} s")
    print(
        f"average chance of leaving {sum(chances) / len(chances):.3f}, offers {offers} ({offers / len(answers):.0%})"
    )


# run main() only when the file is started as a script
if __name__ == "__main__":
    main()
