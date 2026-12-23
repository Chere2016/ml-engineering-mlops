# Churn model monitoring and drift

The churn API from my [earlier labs](../05-churn-api-docker), now watched after launch. It logs every prediction, a weekly check compares the live customers with the training customers, and when they drift, a new model is trained and promoted only if it beats the champion under a fixed rule.

**Result:** a simulated price rise and contract change made the champion's PR-AUC drop from 0.670 to 0.653 on the same customers, with no error anywhere. The drift check caught exactly the three changed columns, and raised no false alarm on a normal week. The retrained model won 20 of 25 fair grading rounds and was promoted. It sends 53 fewer offers in the drifted week, and its average chance of leaving (27.7%) is closer to the real 26.5%.

![The monitoring loop](images/monitoring_loop.png)

## Why monitoring?

A model learns from the customers of the past. When the world changes, for example prices go up, the customers who arrive look different from the ones the model learned from. The API still answers every request with code 200, so nothing looks wrong, but the answers slowly get worse. This change in the incoming data is called **data drift**.

| Word | Meaning |
|---|---|
| **reference data** | the customers the model learned from: the 4,225 training customers |
| **live data** | the customers arriving now, read from the API's log |
| **data drift** | the live data looks different from the reference data |
| **champion** | the model in use, marked with that label in the MLflow registry |
| **candidate** | a newly trained model that wants to replace the champion |
| **challenger** | a candidate that didn't pass the rule, kept in the registry for later |

## The simulation

There's no real live traffic, so I made two weeks from the same customer data as the earlier labs ([prepare_data.py](prepare_data.py)):

- **Week 1:** 1,409 customers the model has never seen, unchanged. A normal week.
- **Week 2:** 1,409 other unseen customers after a change in the world: every bill goes up 30%, and 60% of the two-year contracts become month-to-month (the company stopped renewing them). Who actually leaves stays the same.

![What changed in week 2](outputs/chart1_drift.png)

## 1. Log every prediction

The API writes each prediction to a SQLite file, `logs/predictions.db` ([app/logbook.py](app/logbook.py)): the time, the model version, the chance, the decision and the full customer as JSON. SQLite is a whole database in one file, and it comes with Python. If writing the log fails, the API still answers the customer and writes a warning.

I started the API and sent both weeks to it, one request per customer ([simulate_traffic.py](simulate_traffic.py)):

| | Week 1 | Week 2 |
|---|---|---|
| Real share of leavers | 26.5% | 26.5% |
| Model's average chance of leaving | 26.1% | **30.1%** |
| Offers sent | 689 | **764** |

The customers leave as often as before, but the model now thinks they are riskier, and spends money on more offers.

## 2. Check for drift with Evidently

[monitoring/check_drift.py](monitoring/check_drift.py) reads the newest predictions from the log, compares every column with the training customers using **Evidently**, saves an HTML report, and exits with code 3 when a column drifts.

- **Number columns:** the Wasserstein distance. Picture both groups as piles of sand along the values; it measures how far the sand must move to turn one pile into the other.
- **Category columns:** the Jensen-Shannon distance between the shares of each category, from 0 (same) to 1 (nothing in common).
- A column drifts when its distance is 0.1 or more.

| | Week 1 | Week 2 |
|---|---|---|
| Drifted columns | 0 of 19 (largest distance 0.036) | **3 of 19**: MonthlyCharges 0.618, TotalCharges 0.252, Contract 0.145 |
| Exit code | 0 | **3 (alarm)** |

![The Evidently report for week 2](images/drift_report_week2.png)

The top of the report says "Dataset Drift is NOT detected". Evidently's default only calls the whole table drifted when half of the columns drift. Here 3 of 19 columns changed, but one of them is Contract, the model's strongest column. So my alarm rule is stricter: **any drifted column raises the alarm.** The full reports are in [outputs/drift_week1.html](outputs/drift_week1.html) and [outputs/drift_week2.html](outputs/drift_week2.html) (download and open them in a browser), with short summaries in the JSON files next to them.

The drift check has its own environment in [monitoring/](monitoring). Evidently 0.7.23 doesn't work with pandas 3 yet, which the model needs, and the check never loads the model anyway.

## 3. Run the check on a schedule

The workflow [drift-monitor.yml](../.github/workflows/drift-monitor.yml) runs every Monday on GitHub, and on demand:

1. rebuild the simulation from the public data, and the champion with the same data, settings and seed (it gives exactly the same model as lab 03, which I checked on all 1,409 test customers);
2. check week 1: any failure stops the job;
3. check week 2: exit code 3 means drift was found, any other failure stops the job;
4. only after an alarm: retrain and compare;
5. keep the reports and the decision as a download for 30 days.

In a company, step 1 would be the API's real log. GitHub's computer can't reach the log on my laptop, so it rebuilds the simulation. The rest is the same code. A separate exit code for drift lets the job tell "drift found" (3) from "the script crashed" (1).

## 4. Retrain, compare fairly, promote only if better

[retrain.py](retrain.py) trains a candidate with the champion's settings on the training customers plus the week 2 customers, whose answers we know by now.

**A fair comparison.** A model can't be graded on customers it learned from. So week 2 is cut into 5 parts; each part in turn is kept aside for grading, and the candidate learns from the rest. This is repeated with 5 different cuts: 25 rounds. The champion never saw week 2, so it's graded on the same parts.

**The rule.** The candidate is promoted only if all three are true:
1. its PR-AUC on week 2 is higher on average,
2. it wins in at least 80% of the rounds, so the gain is steady and not luck,
3. it isn't worse than the champion on normal customers (week 1) by more than 0.01.

| | Champion (v1) | Retrained (v2) |
|---|---|---|
| PR-AUC on week 2, average of 25 rounds | 0.6577 | **0.6665** |
| Rounds won | | **20 of 25** |
| PR-AUC on normal customers (week 1) | 0.6504 | 0.6513 |
| Average chance of leaving in week 2 (real: 26.5%) | 30.1% | **27.7%** |
| Offers sent in week 2 | 764 | **711** |
| Cost per customer, with the lab 01 costs | $70.5 | **$68.2** |

![The 25 grading rounds and week 2 in practice](outputs/chart2_retrain.png)

All three checks passed, so version 2 became the champion. After `export_model.py` and a restart, the API reported version 2, and the log shows the version of every prediction, so the moment of the switch is on record.

**An honest note.** The gain is small (+0.009 PR-AUC), and 20 of 25 is exactly the 80% limit. I chose the rule after a first quick look at the data, so this result is a borderline pass. With a stricter rule, such as "at least +0.01 on average", the champion would have stayed and the new model would only be a challenger. That is the point of the step: the rule, not my wish to see a new model, makes the decision.

## Project files

| File | What it does |
|---|---|
| [churn.py](churn.py) | the data split, the pipeline and the simulated drift, shared by all scripts |
| [prepare_data.py](prepare_data.py) | downloads the data and writes the training data, week 1 and week 2 |
| [setup_registry.py](setup_registry.py) | starts this lab's MLflow registry with the champion as version 1 |
| [export_model.py](export_model.py) | copies the current champion into `model/` for the API |
| [app/](app) | the API from lab 05, plus [app/logbook.py](app/logbook.py), which logs every prediction |
| [simulate_traffic.py](simulate_traffic.py) | sends one week of customers to the running API |
| [monitoring/check_drift.py](monitoring/check_drift.py) | the drift report and the alarm, in its own environment |
| [retrain.py](retrain.py) | trains the candidate, compares it in 25 rounds, and promotes it if it passes the rule |
| [make_charts.py](make_charts.py) | draws the two charts in `outputs/` |
| [tests/](tests) and [monitoring/tests/](monitoring/tests) | tests for the API, the log, the model loading and the drift check |
| [docs/how_it_works.md](docs/how_it_works.md) | a step-by-step explanation of every part |

## Run it yourself

You need [uv](https://docs.astral.sh/uv/getting-started/installation/). The data is downloaded by the first script. If lab 03 is next to this folder, its champion is copied; if not, it's trained again with the same settings.

```bash
cd ml-engineering-mlops/06-churn-drift-monitoring
uv run python prepare_data.py
uv run --group train python setup_registry.py
uv run --group train python export_model.py
```

Start the API in one terminal, and send the two weeks from a second one:

```bash
uv run uvicorn app.main:app --port 8000
uv run python simulate_traffic.py --week 1
uv run python simulate_traffic.py --week 2
```

Check each week for drift (1,409 is the size of one week):

```bash
cd monitoring
uv run python check_drift.py --log ../logs/predictions.db --last 1409 --name week2
echo $?        # 3 means drift was found
```

To check week 1 from the log, run it right after sending week 1, or use the file: `--csv ../data/week1.csv --name week1`.

Retrain and compare, then serve the new champion:

```bash
cd ..
uv run --group train python retrain.py
uv run --group train python export_model.py      # then restart the API
uv run python make_charts.py
```

The tests: `uv run pytest` here, and again inside `monitoring/`.

| Setting | Default | What it changes |
|---|---|---|
| `PREDICTION_LOG` | `logs/predictions.db` | where the API writes its log |
| `MODEL_DIR` | `model/` | the model folder the API reads |
| `CHURN_THRESHOLD` | `0.19` | the chance from which an offer is sent |
| `MLFLOW_TRACKING_URI` | `mlflow.db` in this folder | this lab's registry |

## What I learned

- A model can get worse with no error at all. Only a record of the inputs and a comparison with the training data shows it.
- A library's default alarm can be too lax. Choose the rule for your model: here, one drifted column was enough.
- Drift doesn't always hurt a model much. Here the ranking dropped only a little, but the average chance and the number of offers went up, which costs money.
- Compare a new model fairly, on data it hasn't learned from, and write the promotion rule down before you look.
- Monitoring and serving can live in separate environments. They only share the logged data.

## Skills used

Evidently, SQLite logging, FastAPI, MLflow model registry, XGBoost, scikit-learn, repeated cross-validation, GitHub Actions schedules, uv, pytest and matplotlib.
