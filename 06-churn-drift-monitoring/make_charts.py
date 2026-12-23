"""Draw the two result charts of the lab from the tables and the retraining results.

    outputs/chart1_drift.png     what changed: the bills and the contracts, training data vs week 1 vs week 2
    outputs/chart2_retrain.png   the 25 grading rounds, and what the new model changes in week 2

Run it after prepare_data.py and retrain.py:  uv run python make_charts.py
"""

# json reads the retraining result
import json

# matplotlib draws the charts
import matplotlib

# draw into files, without opening a window
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from churn import LAB

# the colours used in the other labs: grey = before, blue = normal week or champion, orange = after or candidate
GREY, BLUE, ORANGE = "#9aa3ad", "#257de0", "#f47230"
OUT = LAB / "outputs"


def chart_drift():
    """Left: monthly bills. Right: the share of each contract type."""
    tables = {name: pd.read_csv(LAB / "data" / f"{name}.csv") for name in ["reference", "week1", "week2"]}
    labels = {"reference": "training data", "week1": "week 1 (normal)", "week2": "week 2 (after the change)"}
    colours = {"reference": GREY, "week1": BLUE, "week2": ORANGE}
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.8))
    # the bills, as outlines so the three groups can be seen on top of each other
    for name, table in tables.items():
        left.hist(
            table["MonthlyCharges"],
            bins=30,
            range=(15, 160),
            density=True,
            histtype="step",
            lw=2.2,
            color=colours[name],
            label=f"{labels[name]}: average ${table['MonthlyCharges'].mean():.0f}",
        )
    left.set(title="Monthly bill", xlabel="dollars per month", ylabel="share of customers")
    left.legend(frameon=False)
    # the contracts, as grouped bars
    kinds = ["Month-to-month", "One year", "Two year"]
    width = 0.27
    for i, (name, table) in enumerate(tables.items()):
        shares = table["Contract"].value_counts(normalize=True).reindex(kinds)
        bars = right.bar(
            [k + (i - 1) * width for k in range(3)],
            shares,
            width - 0.02,
            color=colours[name],
            label=labels[name],
        )
        right.bar_label(bars, labels=[f"{s:.0%}" for s in shares], fontsize=9, padding=2)
    right.set(
        title="Contract", xticks=range(3), xticklabels=kinds, ylabel="share of customers", ylim=(0, 0.8)
    )
    right.legend(frameon=False)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "What changed in week 2: bills +30%, and 60% of two-year contracts became month-to-month",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(OUT / "chart1_drift.png", dpi=130)
    plt.close(fig)


def chart_retrain():
    """Left: PR-AUC of both models in the 25 rounds. Right: offers and average chance in week 2."""
    rounds = pd.read_csv(OUT / "retrain_rounds.csv")
    result = json.loads((OUT / "retrain_result.json").read_text())
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.4, 1]})
    # one line per round, from the champion's score to the candidate's
    for _, row in rounds.iterrows():
        colour = ORANGE if row["gain"] > 0 else GREY
        left.plot([0, 1], [row["champion"], row["candidate"]], color=colour, lw=1.3, alpha=0.8)
    left.scatter([0] * len(rounds), rounds["champion"], color=BLUE, zorder=3, s=22)
    left.scatter([1] * len(rounds), rounds["candidate"], color=ORANGE, zorder=3, s=22)
    left.set(
        xticks=[0, 1],
        xlim=(-0.3, 1.3),
        ylabel="PR-AUC on the week 2 part kept aside",
        title=f"25 grading rounds: the new model wins {result['rounds_won']} (orange lines go up)",
    )
    left.set_xticklabels(
        [
            f"champion (v{result['champion_version']})\naverage {result['week2_pr_auc_champion']:.4f}",
            f"retrained (v{result['candidate_version']})\naverage {result['week2_pr_auc_candidate']:.4f}",
        ]
    )
    # what that means for the business in week 2
    names = ["champion", "retrained"]
    offers = [result["week2_offers_champion"], result["week2_offers_candidate"]]
    bars = right.bar(names, offers, color=[BLUE, ORANGE], width=0.55)
    right.bar_label(
        bars,
        labels=[
            f"{o} offers\naverage chance {c:.1%}\n${cost:.1f} per customer"
            for o, c, cost in zip(
                offers,
                [result["week2_average_chance_champion"], result["week2_average_chance_candidate"]],
                [result["week2_cost_per_customer_champion"], result["week2_cost_per_customer_candidate"]],
            )
        ],
        padding=4,
        fontsize=10,
    )
    right.set(
        ylim=(0, 1000),
        ylabel="offers sent to the 1,409 week 2 customers",
        title=f"Week 2 in practice (real share of leavers {result['week2_real_share_of_leavers']:.1%})",
    )
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "chart2_retrain.png", dpi=130)
    plt.close(fig)


# run both only when the file is started as a script
if __name__ == "__main__":
    chart_drift()
    chart_retrain()
    print("charts saved in", OUT)
