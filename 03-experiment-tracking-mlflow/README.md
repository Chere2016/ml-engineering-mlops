# Tracking experiments with MLflow

I logged 12 churn model experiments with MLflow, compared them, put the best one in a model registry, and loaded it by name from a separate script. The main work is in [notebooks/01_track_experiments.ipynb](notebooks/01_track_experiments.ipynb), with a comment on every line of code.

**Result:** every score can be traced back to its settings, its data and the saved model. The run with the highest score was a broken one, and a tag kept it out of the registry.

![From experiments to the model in use](images/mlflow.png)

## Why track experiments?

After many trainings, nobody remembers which settings gave which score, or which file holds the best model. MLflow writes it down for every training.

| Word | Meaning |
|---|---|
| Run | one training of one model, with its settings, scores and the saved model |
| Experiment | a group of runs that belong together |
| Parameter | a setting, such as the number of trees |
| Metric | a result, such as PR-AUC |
| Tag | a label, such as "this run has a leak" |
| Registry | a list of models chosen for use, with version numbers |
| Alias | a name that points to one version, such as `champion` |

## The experiments

The data is IBM's Telco Customer Churn sample: 7,043 customers of a made-up phone company, and whether they left. The models and ideas come from [lab 01](../01-churn-model-evaluation) and [lab 02](../02-leak-free-pipeline). **PR-AUC** says how well a model finds the customers who leave. Random guessing gets 0.265, and 1 is perfect.

| Run | PR-AUC in cross-validation | PR-AUC on new customers |
|---|---|---|
| Logistic regression + leak | 0.963 | **0.493** |
| **Boosting, tuned (champion)** | **0.679** | 0.650 |
| Boosting, tuned + new features | 0.678 | 0.653 |
| Boosting, tuned, depth 3 | 0.676 | 0.650 |
| Random forest, bigger leaves | 0.674 | 0.638 |
| Logistic regression + new features | 0.669 | 0.651 |
| Logistic regression, alpha 0.1 | 0.668 | 0.643 |
| Logistic regression, alpha 1 | 0.667 | 0.642 |
| Logistic regression, alpha 10 | 0.665 | 0.642 |
| Random forest | 0.623 | 0.599 |
| Boosting, default settings | 0.619 | 0.605 |
| Baseline | 0.265 | 0.265 |

The top run uses a column made from the answers, a mistake I made on purpose in lab 02. It looks best and is the worst of the real models. I tagged it `leak = yes` and filtered it out before choosing.

Below it, the best runs are almost tied. My rule is simple: the highest cross-validation score without a known leak becomes the champion.

![Comparison of the runs in the MLflow page](images/runs_comparison.png)

## The registry

The first champion was the simple logistic regression (version 1). Then the tuned boosting model took over (version 2). The code that uses the model didn't change, because it only asks for `champion`.

![The registry with two versions, version 2 is the champion](images/registry.png)

[predict_with_champion.py](predict_with_champion.py) is a separate program that knows only the name:

```text
churn-model@champion is version 2, from run 5e38081a19624b59b0bf642431ce0cce
7206-PQBBZ: 54% chance of leaving
9605-WGJVW: 82% chance of leaving
4123-DVHPH: 61% chance of leaving
3196-NVXLZ: 48% chance of leaving
2192-OZITF: 2% chance of leaving
```

## Files

| File | What it does |
|---|---|
| `churn.py` | the data split and the pipeline from labs 01 and 02 |
| `notebooks/01_track_experiments.ipynb` | logs, compares and registers the models |
| `predict_with_champion.py` | loads the champion by name and predicts |

## What I learned

- The highest number is not always the best model. Write down what you know about a run, not only its score.
- Logging the data fingerprint matters as much as logging the settings. Two scores on different data can't be compared.
- An alias separates choosing a model from using it, and makes it easy to go back.

## Run it yourself

You need [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone https://github.com/Chere2016/ml-engineering-mlops.git
cd ml-engineering-mlops/03-experiment-tracking-mlflow
uv sync
mkdir -p data
curl -L -o data/telco_churn.csv https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
```

Open the notebook and run all cells. It takes about a minute. Then load the champion, and look at the runs on http://127.0.0.1:5000:

```bash
uv run python predict_with_champion.py
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Skills used

MLflow tracking and model registry, scikit-learn pipelines, XGBoost, and choosing a model with a clear rule.
