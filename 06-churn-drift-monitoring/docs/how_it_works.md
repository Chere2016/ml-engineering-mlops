# How the monitoring lab works, step by step

This guide explains every part of the lab in simple words. You only need to know the API from labs 04 and 05: a program that waits at a web address, takes a customer, and answers with the chance that the customer leaves.

## Contents

1. [The big picture](#1-the-big-picture)
2. [Words you need](#2-words-you-need)
3. [Step 0: prepare the simulation](#3-step-0-prepare-the-simulation)
4. [Step 1: the API writes a log](#4-step-1-the-api-writes-a-log)
5. [Step 2: send two weeks of customers](#5-step-2-send-two-weeks-of-customers)
6. [Step 3: the drift check](#6-step-3-the-drift-check)
7. [Step 4: the check runs every Monday on GitHub](#7-step-4-the-check-runs-every-monday-on-github)
8. [Step 5: retrain, compare, promote](#8-step-5-retrain-compare-promote)
9. [Common mistakes](#9-common-mistakes)

## 1. The big picture

A shop's scale is checked once, when it's installed. Years later it may weigh a little wrong, and nobody notices, because it still shows a number. A model is the same: it still answers, but it may be wrong.

The model learned from customers who paid about $65 a month. If prices go up and customers pay $83, the model meets customers it has never seen. It still answers every request, so the API shows no error. We only notice if we **watch**:

```
customers --> API --> answer
               |
               v
             log  --(every Monday)-->  drift check  --(alarm)-->  retrain and compare
                                                                        |
                    API <-- export the new champion <-- registry <------+  (only if it's better)
```

## 2. Words you need

| Word | Meaning | In this lab |
|---|---|---|
| **log** | a record of every request and answer | `logs/predictions.db` |
| **SQLite** | a whole database in one file, part of Python | the log file |
| **reference data** | the customers the model learned from | `data/reference.csv`, 4,225 customers |
| **live data** | the customers arriving now | the newest rows of the log |
| **data drift** | live data looks different from the reference data | bills +30%, more monthly contracts |
| **Evidently** | an open-source library that compares two tables and makes a drift report | `monitoring/check_drift.py` |
| **exit code** | the number a program gives back when it ends. 0 = fine, other = problem | 3 = drift found |
| **schedule (cron)** | run a job at fixed times | every Monday at 06:00 |
| **candidate** | a newly trained model that may replace the champion | version 2 |
| **calibration** | whether the average chance matches the real share | 30.1% said vs 26.5% real |

## 3. Step 0: prepare the simulation

We have no real company, so we make the weeks ourselves ([prepare_data.py](../prepare_data.py)):

```bash
uv run python prepare_data.py
```

It splits the data exactly as in labs 01 to 03, then:

| File | Customers | What it is |
|---|---|---|
| `data/reference.csv` | 4,225 | the training customers: what the champion learned from |
| `data/week1.csv` | 1,409 | unseen customers, unchanged: a normal week |
| `data/week2.csv` | 1,409 | other unseen customers, changed by `apply_drift` in [churn.py](../churn.py) |

`apply_drift` does two things:

```python
table["MonthlyCharges"] = (table["MonthlyCharges"] * 1.30).round(2)  # every bill +30%
moved = rng.choice(two_year, size=int(0.60 * len(two_year)), replace=False)
table.loc[moved, "Contract"] = "Month-to-month"  # 60% of two-year -> monthly
```

The Churn column (who left) is **not** changed: the same people, with new bills and new contracts.

Then this lab gets its own MLflow registry, so lab 03 is never changed:

```bash
uv run --group train python setup_registry.py     # champion = version 1
uv run --group train python export_model.py       # copy it into model/ for the API
```

## 4. Step 1: the API writes a log

[app/logbook.py](../app/logbook.py) adds one row per prediction to a SQLite file:

```
id  logged_at             model_version  churn_probability  send_offer  customer
1   2026-12-23T01:52:41Z  1              0.5444             1           {"gender": "Male", ...}
```

In [app/main.py](../app/main.py), `/predict` now does one more thing after the model answers:

```python
send_offer = probability >= THRESHOLD
try:
    log(customer.model_dump(), probability, send_offer, loaded.version)  # write the row
except Exception:
    logger.exception("could not log the prediction")  # warn, but go on
return Prediction(...)  # the customer still gets the answer
```

Two choices to notice:
- **The customer is stored as JSON text.** If a new field is added one day, the table doesn't need a new column.
- **A logging error never blocks the answer.** The customer matters more than the log. A test checks this with a log that always fails.

`log` is passed into `create_app`, like the model loader in lab 04. So the tests can point it to a temporary file, and never touch the real log.

## 5. Step 2: send two weeks of customers

```bash
uv run uvicorn app.main:app --port 8000          # terminal 1
uv run python simulate_traffic.py --week 1       # terminal 2
uv run python simulate_traffic.py --week 2
```

[simulate_traffic.py](../simulate_traffic.py) removes the Churn column and sends each customer to `/predict`, like 1,409 real callers. The output:

```
week 1: sent 1409 customers in 13 s
average chance of leaving 0.261, offers 689 (49%)
week 2: sent 1409 customers in 14 s
average chance of leaving 0.301, offers 764 (54%)
```

In both weeks, 26.5% really leave. But in week 2 the model says 30.1% on average and sends 75 more offers. No error, but money is lost.

## 6. Step 3: the drift check

```bash
cd monitoring
uv run python check_drift.py --log ../logs/predictions.db --last 1409 --name week2
```

What [check_drift.py](../monitoring/check_drift.py) does:

1. read the training customers (`--reference`) and the newest 1,409 rows of the log (`--last`);
2. drop `Churn` and `customerID` (an ID is different for every customer, so comparing it means nothing);
3. let Evidently compare each column;
4. save `outputs/drift_week2.html` (the full report) and `outputs/drift_week2.json` (a short summary);
5. print the most changed columns, and exit with **3** if any column drifted.

**How a column is compared.** Evidently picks the method by the kind of column:

- **Numbers, the Wasserstein distance.** Picture the training bills as a pile of sand along a ruler from $20 to $120, and the week 2 bills as another pile. The distance is how much sand must move, and how far, to make the piles the same, scaled so that 0.1 is a clear change. Week 2's bills: 0.618.
- **Categories, the Jensen-Shannon distance.** It compares the shares: training data 55% / 20% / 24% for monthly / one-year / two-year contracts, week 2 69% / 21% / 10%. 0 means the same shares. Week 2's contracts: 0.145.

**Why our own rule.** Evidently's default calls the whole table drifted only when half of the columns drift. Here, 3 of 19 drifted, so its report says "Dataset Drift is NOT detected". But Contract is the model's strongest column, so we raise the alarm for any drifted column (`--max-drifted 0`).

**Why a separate environment.** Evidently 0.7.23 breaks with pandas 3, and the model needs pandas 3.1.2. The drift check never loads the model; it only reads tables. So `monitoring/` has its own `pyproject.toml` with pandas 2.

## 7. Step 4: the check runs every Monday on GitHub

[.github/workflows/drift-monitor.yml](../../.github/workflows/drift-monitor.yml):

```yaml
on:
  schedule:
    - cron: "0 6 * * 1"      # minute 0, hour 6, any day of the month, any month, Monday (1)
  workflow_dispatch:         # plus a "Run workflow" button
```

The important step reads the exit code:

```bash
code=0
uv run --locked python check_drift.py --csv ../data/week2.csv --name week2 || code=$?
if [ "$code" -eq 3 ]; then echo "found=yes" >> "$GITHUB_OUTPUT"      # drift: go on to retraining
elif [ "$code" -eq 0 ]; then echo "found=no" >> "$GITHUB_OUTPUT"     # all fine
else exit "$code"; fi                                                 # a crash: stop the job
```

- `|| code=$?` means "if the command fails, remember its exit code instead of stopping".
- `$GITHUB_OUTPUT` passes a value to the next steps. The retrain step has `if: steps.drift.outputs.found == 'yes'`.

GitHub can't reach the log on my laptop, so the job rebuilds the simulation from the public data. Without lab 03, `setup_registry.py` trains the champion again with the same data, settings and seed, and gets exactly the same model. I tested the whole job in a clean folder without lab 03, and it gave the same numbers.

## 8. Step 5: retrain, compare, promote

```bash
uv run --group train python retrain.py
```

**The candidate.** The same recipe as the champion (the same XGBoost settings), but trained on more data: the old training customers **plus** the week 2 customers, whose answers we know by now. Only the data changes, so any difference comes from the data.

**Grading fairly.** A model can't be graded on customers it learned from. So:

```
week 2 = [ part 1 | part 2 | part 3 | part 4 | part 5 ]

round 1: candidate learns from old + parts 2-5, both models graded on part 1
round 2: candidate learns from old + parts 1,3,4,5, both graded on part 2
...
then the same with 4 other random cuts: 25 rounds
```

`RepeatedStratifiedKFold(n_splits=5, n_repeats=5)` makes these cuts. "Stratified" keeps the share of leavers the same in each part.

**The decision.** The `decide` function applies the rule:

```python
checks = {
    "higher PR-AUC on week 2 on average": mean_gain > 0,
    "wins in at least 80% of rounds": win_share >= 0.80,
    "week 1 not worse by more than 0.01": week1_change >= -0.01,
}
return all(checks.values()), checks
```

The third check matters: a model that learns the new customers but forgets the old ones isn't better.

**The result:**

```
week 2 PR-AUC: champion 0.6577, candidate 0.6665
week 1 PR-AUC: champion 0.6504, candidate 0.6513
  [x] higher PR-AUC on week 2 on average (+0.0089)
  [x] wins in at least 80% of rounds (80%)
  [x] week 1 not worse by more than 0.01 (+0.0009)
PROMOTED: version 2 is the new champion.
```

**What happens in the registry.** The candidate is always saved as a new version. Only the label changes:
- rule passed: the label `champion` moves to the new version;
- rule failed: the new version gets the label `challenger`, and the champion stays.

Then `export_model.py` copies the new champion into `model/`, and after a restart `/health` says version 2.

## 9. Common mistakes

- **Logging only the answers.** Without the inputs, you can't see why the answers changed.
- **Comparing the ID column.** Every ID is new, so it always looks drifted. Leave it out.
- **Trusting a library's default threshold.** Evidently's "half of the columns" rule would have stayed silent here.
- **Grading the new model on data it learned from.** It always looks better. Keep a part aside.
- **Deciding after looking at the results.** Write the rule first. I chose mine after a quick look, and the result is exactly on the limit (20 of 25), so I say so in the README.
- **Forgetting the old customers.** A retrained model must still work on normal customers.
- **Using the same exit code for "drift" and "crash".** Then a broken script looks like drift, or the other way round.
- **Not updating the reference after retraining.** The new champion learned from the old customers plus week 2. If the reference stays the old training data, next week's check raises the same alarm again. In a real setup, the reference should be the data the current champion learned from.
