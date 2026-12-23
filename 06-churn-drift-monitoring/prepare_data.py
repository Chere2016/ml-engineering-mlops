"""Make the three tables of the simulation: the training data, a normal week and a drifted week.

    data/reference.csv   the 4,225 training customers: what the champion learned from
    data/week1.csv       1,409 new customers, unchanged: a normal week
    data/week2.csv       1,409 other customers after the change: prices +30%, and 60% of
                         two-year contracts moved to month-to-month

Every table keeps the Churn column. The API never sees it: in real life we only learn later
which customers left. The retraining step uses it.

Run it with:  uv run python prepare_data.py
"""

# urllib downloads the raw file; it comes with Python
import urllib.request

# the data, the split and the drift, shared by the whole lab
from churn import DATA_FILE, DATA_URL, LAB, apply_drift, split_three


def main():
    """Download the raw file if needed, then write the three tables."""
    # get the raw file the first time
    if not DATA_FILE.exists():
        DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, DATA_FILE)
        print("downloaded", DATA_FILE)
    # the same three parts as in labs 01 to 03
    train, new, test = split_three()
    # week 2 is the test part after the change in the world
    week2 = apply_drift(test)
    # write the tables next to the raw file
    for name, table in [("reference", train), ("week1", new), ("week2", week2)]:
        path = LAB / "data" / f"{name}.csv"
        table.to_csv(path, index=False)
        print(f"{name:10} {len(table):5} customers -> {path.relative_to(LAB)}")


# run main() only when the file is started as a script
if __name__ == "__main__":
    main()
