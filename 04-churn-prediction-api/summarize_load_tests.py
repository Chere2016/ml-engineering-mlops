"""Turn the Locust result files into one table and one chart."""

# Path builds folder and file paths
from pathlib import Path

# matplotlib draws the chart
import matplotlib.pyplot as plt

# pandas reads the result files
import pandas as pd

# the folder of this file
LAB = Path(__file__).resolve().parent
# where Locust saved its results
RESULTS = LAB / "outputs" / "load_test"
# the four test setups, in the order they are shown
SETUPS = {
    "single_user": "1 user, 1 worker",
    "one_worker": "50 users, 1 worker",
    "four_workers": "50 users, 4 workers",
    "eight_workers": "50 users, 8 workers",
}

# one row per setup
rows = []
# read each result file
for file_name, label in SETUPS.items():
    # the line that sums up all requests
    total = pd.read_csv(RESULTS / f"{file_name}_stats.csv").query("Name == 'Aggregated'").iloc[0]
    # keep the numbers that matter
    rows.append(
        {
            "setup": label,
            "requests": int(total["Request Count"]),
            "failures": int(total["Failure Count"]),
            "requests per second": round(total["Requests/s"], 1),
            "median ms": int(total["50%"]),
            "p95 ms": int(total["95%"]),
        }
    )
# all rows as a table
table = pd.DataFrame(rows)
# save it
table.to_csv(LAB / "outputs" / "load_test_summary.csv", index=False)
# show it
print(table.to_string(index=False))

# two charts side by side, each with its own scale
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
# the three setups with 50 users, where the number of workers changes
busy = table.iloc[1:]
# short names under the bars
names = ["1 worker", "4 workers", "8 workers"]
# left: how many answers per second
bars = left.bar(names, busy["requests per second"], color="#257de0", width=0.6)
# the number above each bar
left.bar_label(bars, padding=3)
# title and axis name
left.set(title="Answers per second (higher is better)", ylabel="Requests per second")
# right: how long the slowest 5% waited
bars = right.bar(names, busy["p95 ms"], color="#f47230", width=0.6)
# the number above each bar
right.bar_label(bars, fmt="%d ms", padding=3)
# title and axis name
right.set(title="95% of answers came within (lower is better)", ylabel="Milliseconds")
# remove the top and right frame lines
for ax in (left, right):
    ax.spines[["top", "right"]].set_visible(False)
# one title for both
fig.suptitle("50 users at the same time: more workers, shorter queue")
# make sure nothing is cut off
plt.tight_layout()
# save the chart
plt.savefig(LAB / "outputs" / "load_test.png", dpi=150)
