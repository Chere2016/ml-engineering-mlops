"""Compare live customers with the training customers, write a report, and fail when they drift.

WHAT DRIFT IS
-------------
The model learned from the training customers (the "reference"). If the customers who arrive
now look different, for example higher bills, the model meets cases it hasn't learned from, and
its answers can get worse without any error. That change is called data drift.

HOW EACH COLUMN IS COMPARED (chosen by Evidently)
-------------------------------------------------
- Number columns (tenure, MonthlyCharges, TotalCharges): the Wasserstein distance. Picture both
  groups as piles of sand along a line of values; it measures how far the sand must move to turn
  one pile into the other, scaled so that 0.1 is a clear change.
- Category columns (Contract, gender, ...): the Jensen-Shannon distance between the shares of each
  category, from 0 (same shares) to 1 (nothing in common).
- A column counts as drifted when its distance is 0.1 or more.

THE ALARM RULE
--------------
The script exits with code 3 when more columns drift than allowed (--max-drifted, default 0:
any drifted column raises the alarm). Evidently's own default only calls the whole
table drifted when half of the columns drift; that would miss a change in a few important
columns, such as Contract, the model's strongest column.

An exit code is the number a program gives back when it ends: 0 means success, anything else
means failure. GitHub Actions, cron and other tools read it to decide what happens next.
We use 3 for "drift found", so a scheduler can tell it apart from a crash, which gives 1.

Run it from this folder:

    uv run python check_drift.py --log ../logs/predictions.db --last 1409 --name week2
    uv run python check_drift.py --csv ../data/week1.csv --name week1
"""

# argparse reads the options from the command line
import argparse

# json writes the short summary file
import json

# re finds the column name and method inside Evidently's metric names
import re

# sqlite3 reads the API's prediction log
import sqlite3

# sys ends the script with a chosen exit code
import sys

# datetime gives the time of the check
from datetime import UTC, datetime

# Path builds folder and file paths
from pathlib import Path

# pandas works with tables
import pandas as pd

# Evidently builds the drift report
from evidently import Report
from evidently.presets import DataDriftPreset

# this folder, and the lab folder above it
HERE = Path(__file__).resolve().parent
LAB = HERE.parent
# columns that are never compared: the answer, and an ID that is different for every customer
NOT_COMPARED = ["Churn", "customerID"]
# the exit code that means "drift found"
DRIFT_EXIT_CODE = 3


def prepare(table):
    """Keep only the customer columns, with TotalCharges as a number."""
    # drop the columns that are not compared, if they are there
    table = table.drop(columns=[c for c in NOT_COMPARED if c in table.columns])
    # the raw file has TotalCharges as text with blanks; make it a number everywhere
    table["TotalCharges"] = pd.to_numeric(table["TotalCharges"], errors="coerce")
    return table.reset_index(drop=True)


def read_csv(path):
    """A table of customers from a CSV file."""
    return prepare(pd.read_csv(path))


def read_log(path, last):
    """The customers of the last predictions in the API's log."""
    with sqlite3.connect(path) as connection:
        # the newest rows first, then put back in time order
        rows = connection.execute(
            "SELECT customer FROM predictions ORDER BY id DESC LIMIT ?", (last,)
        ).fetchall()[::-1]
    connection.close()
    # each row holds one customer as JSON text; turn them into one table
    return prepare(pd.DataFrame([json.loads(row[0]) for row in rows]))


def drift_scores(reference, current):
    """Run Evidently and give back the report and one row per column: method, distance, drifted."""
    # the same columns, in the same order, in both tables
    current = current[reference.columns]
    # the data drift preset compares every column
    report = Report([DataDriftPreset()]).run(current_data=current, reference_data=reference)
    rows = []
    # the first metric is the count of drifted columns; the others are one per column
    for metric in report.dict()["metrics"][1:]:
        column, method, threshold = re.search(
            r"column=(.+?),method=(.+?),threshold=([\d.]+)", metric["metric_name"]
        ).groups()
        distance = float(metric["value"])
        rows.append(
            {
                "column": column,
                "method": method,
                "distance": round(distance, 3),
                "threshold": float(threshold),
                "drifted": distance >= float(threshold),
            }
        )
    return report, pd.DataFrame(rows)


def main():
    """Compare, save the report and the summary, and set the exit code."""
    parser = argparse.ArgumentParser(description="Check live customers for drift against the training data.")
    parser.add_argument("--reference", default=str(LAB / "data" / "reference.csv"), help="training customers")
    parser.add_argument("--csv", help="a CSV of live customers")
    parser.add_argument("--log", help="the API's prediction log (SQLite file)")
    parser.add_argument("--last", type=int, default=1000, help="how many of the newest predictions to check")
    parser.add_argument("--name", default="latest", help="name of the report files")
    parser.add_argument("--max-drifted", type=int, default=0, help="drifted columns allowed before failing")
    parser.add_argument("--out", default=str(LAB / "outputs"), help="folder for the report files")
    args = parser.parse_args()

    # the two groups of customers
    reference = read_csv(args.reference)
    current = read_log(args.log, args.last) if args.log else read_csv(args.csv)
    # the comparison
    report, scores = drift_scores(reference, current)
    drifted = scores[scores["drifted"]]

    # save the full report, to open in a browser
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report.save_html(str(out / f"drift_{args.name}.html"))
    # save a short summary, easy to read for people and programs
    summary = {
        "checked_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "reference_rows": len(reference),
        "current_rows": len(current),
        "drifted_columns": drifted["column"].tolist(),
        "alarm": len(drifted) > args.max_drifted,
        "columns": scores.to_dict(orient="records"),
    }
    (out / f"drift_{args.name}.json").write_text(json.dumps(summary, indent=2) + "\n")

    # print the result
    print(f"compared {len(current)} live customers with {len(reference)} training customers")
    print(scores.sort_values("distance", ascending=False).head(6).to_string(index=False))
    print(f"drifted columns: {len(drifted)} of {len(scores)} {drifted['column'].tolist()}")
    print(f"report: {out / f'drift_{args.name}.html'}")
    # the alarm: exit code 3
    if summary["alarm"]:
        print(f"DRIFT ALARM: {len(drifted)} drifted columns, at most {args.max_drifted} allowed")
        sys.exit(DRIFT_EXIT_CODE)
    print("no drift alarm")


# run main() only when the file is started as a script
if __name__ == "__main__":
    main()
