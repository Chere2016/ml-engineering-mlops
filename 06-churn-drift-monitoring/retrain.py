"""Retrain the model on the new customers, compare it fairly with the champion, and promote it only if it wins.

THE SITUATION
-------------
The drift check raised an alarm for week 2. Some weeks later we also know which of those customers
left (the Churn column). Now we can train a new model, the "candidate", on the old training
customers plus the week 2 customers, and ask: is it really better than the champion?

A FAIR COMPARISON
-----------------
A model can't be graded on customers it learned from. So week 2 is cut into 5 parts. Each part
in turn is kept aside for grading; the candidate learns from the training customers plus the other
4 parts. Both models are graded on the part kept aside, with PR-AUC as in the earlier labs. This is
done 5 times with different cuts, so 25 rounds in all. (The champion never saw week 2, so it can be
graded on every part.)

THE PROMOTION RULE (decided before looking at the result of this script)
--------------------------------------------------------------------------
The candidate becomes the champion only if all three are true:
    1. its PR-AUC on week 2 is higher on average,
    2. it wins in at least 80% of the 25 rounds (the gain is steady, not luck),
    3. it is not worse than the champion on normal customers (week 1) by more than 0.01.
Otherwise the champion stays, and the candidate is kept in the registry as "challenger".

WHAT GETS LOGGED
----------------
One MLflow run with the settings, the scores and the final candidate (trained on the training
customers plus all of week 2), registered as a new version. outputs/retrain_result.json and
outputs/retrain_rounds.csv hold the same results for the README and the charts.

Run it with:  uv run --group train python retrain.py
"""

# json writes the result file
import json

# MLflow keeps the runs and the registry
import mlflow

# NumPy averages the round scores
import numpy as np

# pandas works with tables
import pandas as pd

# the score, and the 5 x 5 cuts of week 2
from sklearn.metrics import average_precision_score
from sklearn.model_selection import RepeatedStratifiedKFold
from xgboost import XGBClassifier

from churn import CHAMPION_SETTINGS, LAB, SEED, answers, customers, make_pipeline, split_three
from setup_registry import MODEL_NAME, log_pipeline, use_registry

# the promotion rule
MIN_WIN_SHARE = 0.80
MAX_WEEK1_LOSS = 0.01
# the costs from lab 01, only to show what the change means in money
THRESHOLD, OFFER_COST, MISSED_LEAVER_COST = 0.19, 100, 500


def decide(gains, week1_change):
    """Apply the promotion rule. Gives back True or False and the reason for each part."""
    # the average gain and the share of rounds the candidate won
    mean_gain, win_share = float(np.mean(gains)), float(np.mean(np.array(gains) > 0))
    checks = {
        f"higher PR-AUC on week 2 on average ({mean_gain:+.4f})": mean_gain > 0,
        f"wins in at least {MIN_WIN_SHARE:.0%} of rounds ({win_share:.0%})": win_share >= MIN_WIN_SHARE,
        f"week 1 not worse by more than {MAX_WEEK1_LOSS} ({week1_change:+.4f})": week1_change
        >= -MAX_WEEK1_LOSS,
    }
    return all(checks.values()), checks


def cost_per_customer(y, chance):
    """Average cost per customer with the lab 01 threshold: offers sent plus leavers missed."""
    offer = chance >= THRESHOLD
    return float((offer.sum() * OFFER_COST + ((~offer) & (y == 1)).sum() * MISSED_LEAVER_COST) / len(y))


def new_model():
    """A fresh pipeline with the champion's settings: only the data changes, not the recipe."""
    return make_pipeline(XGBClassifier(**CHAMPION_SETTINGS))


def main():
    """Compare in 25 rounds, decide, log, and promote if the rule says so."""
    use_registry()
    client = mlflow.MlflowClient()
    # the three tables from prepare_data.py, now with the answers
    reference, week1, week2 = (
        pd.read_csv(LAB / "data" / f"{name}.csv") for name in ["reference", "week1", "week2"]
    )
    X_old, y_old = customers(reference), answers(reference)
    X2, y2 = customers(week2), answers(week2)
    # the champion now
    champion_version = client.get_model_version_by_alias(MODEL_NAME, "champion")
    champion = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{champion_version.version}")
    champion_chance = champion.predict_proba(X2)[:, 1]

    # 25 rounds: 5 cuts of week 2, repeated 5 times
    rounds = []
    # the candidate's chance for every week 2 customer, from the first 5 rounds (each customer kept aside once)
    candidate_chance = np.zeros(len(X2))
    cuts = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    for number, (learn, grade) in enumerate(cuts.split(X2, y2)):
        # the candidate learns from the old customers plus 4 parts of week 2
        candidate = new_model().fit(pd.concat([X_old, X2.iloc[learn]]), pd.concat([y_old, y2.iloc[learn]]))
        chance = candidate.predict_proba(X2.iloc[grade])[:, 1]
        if number < 5:
            candidate_chance[grade] = chance
        # both graded on the part kept aside
        rounds.append(
            {
                "round": number + 1,
                "champion": average_precision_score(y2.iloc[grade], champion_chance[grade]),
                "candidate": average_precision_score(y2.iloc[grade], chance),
            }
        )
    rounds = pd.DataFrame(rounds)
    rounds["gain"] = rounds["candidate"] - rounds["champion"]

    # the final candidate learns from all of week 2
    final = new_model().fit(pd.concat([X_old, X2]), pd.concat([y_old, y2]))
    # both on normal customers (week 1), which neither model learned from
    week1_champion = average_precision_score(answers(week1), champion.predict_proba(customers(week1))[:, 1])
    week1_candidate = average_precision_score(answers(week1), final.predict_proba(customers(week1))[:, 1])
    # the decision
    promote, checks = decide(rounds["gain"].tolist(), week1_candidate - week1_champion)

    # the champion on the same week 2 customers before the change (the test part, unchanged)
    _, _, before = split_three()
    before_change = average_precision_score(answers(before), champion.predict_proba(customers(before))[:, 1])

    # the results, also in money and in calibration (average chance against the real share)
    result = {
        "champion_version": champion_version.version,
        "week2_pr_auc_champion_before_change": round(before_change, 4),
        "week2_pr_auc_champion_after_change": round(average_precision_score(y2, champion_chance), 4),
        "week2_pr_auc_champion": round(rounds["champion"].mean(), 4),
        "week2_pr_auc_candidate": round(rounds["candidate"].mean(), 4),
        "mean_gain": round(rounds["gain"].mean(), 4),
        "rounds_won": int((rounds["gain"] > 0).sum()),
        "rounds": len(rounds),
        "week1_pr_auc_champion": round(week1_champion, 4),
        "week1_pr_auc_candidate": round(week1_candidate, 4),
        "week2_real_share_of_leavers": round(float(y2.mean()), 3),
        "week2_average_chance_champion": round(float(champion_chance.mean()), 3),
        "week2_average_chance_candidate": round(float(candidate_chance.mean()), 3),
        "week2_offers_champion": int((champion_chance >= THRESHOLD).sum()),
        "week2_offers_candidate": int((candidate_chance >= THRESHOLD).sum()),
        "week2_cost_per_customer_champion": round(cost_per_customer(y2, champion_chance), 1),
        "week2_cost_per_customer_candidate": round(cost_per_customer(y2, candidate_chance), 1),
        "checks": checks,
        "promoted": promote,
    }

    # one MLflow run for the candidate, registered as a new version
    with mlflow.start_run(run_name="retrained after drift") as run:
        mlflow.log_params({**CHAMPION_SETTINGS, "trained_on": "reference + week2"})
        mlflow.log_metrics(
            {k: v for k, v in result.items() if isinstance(v, (int, float)) and k != "promoted"}
        )
        mlflow.set_tags({"compared_with": f"version {champion_version.version}", "promoted": str(promote)})
        log_pipeline(final, X_old.head(5))
    number = mlflow.register_model(f"runs:/{run.info.run_id}/model", MODEL_NAME).version
    result["candidate_version"] = number
    # move the champion label only if the rule said so; otherwise label it challenger
    client.set_registered_model_alias(MODEL_NAME, "champion" if promote else "challenger", number)

    # save and print the results
    (LAB / "outputs").mkdir(exist_ok=True)
    rounds.round(4).to_csv(LAB / "outputs" / "retrain_rounds.csv", index=False)
    (LAB / "outputs" / "retrain_result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"week 2 PR-AUC: champion {result['week2_pr_auc_champion']}, candidate {result['week2_pr_auc_candidate']}"
    )
    print(
        f"week 1 PR-AUC: champion {result['week1_pr_auc_champion']}, candidate {result['week1_pr_auc_candidate']}"
    )
    for check, passed in checks.items():
        print(f"  [{'x' if passed else ' '}] {check}")
    if promote:
        print(f"PROMOTED: version {number} is the new champion. Run export_model.py and restart the API.")
    else:
        print(f"KEPT: version {champion_version.version} stays champion; version {number} is the challenger.")


# run main() only when the file is started as a script
if __name__ == "__main__":
    main()
