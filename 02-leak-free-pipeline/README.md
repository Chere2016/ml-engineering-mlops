# A leak-free pipeline from raw rows to predictions

I put every step of a churn model into one scikit-learn pipeline, measured whether new features help, and caused data leakage on purpose to see what it does. The work is in [notebooks/01_leak_free_pipeline.ipynb](notebooks/01_leak_free_pipeline.ipynb), with a comment on every line of code.

**Result:** a column made from the answers promised a score of 0.96 and delivered 0.49 on new customers. The same idea inside the pipeline promised 0.67 and delivered 0.64, an honest estimate.

![Promised and real scores with and without the leak](outputs/chart1_leakage.png)

## The data

Telco Customer Churn is a sample dataset from IBM about a made-up phone and internet company. Each of the 7,043 rows is one customer: their services, contract and bills, and whether they left (**churn**). 26.5% of them left. It is the same data as in [lab 01](../01-churn-model-evaluation), where I compared the models.

The scores here are **PR-AUC**: how well the model finds the customers who leave, over all thresholds. 1 is perfect, and random guessing gets 0.265.

## One pipeline

A real system gets raw rows, not a clean table. If the preparation lives in separate pieces of code, it is easy to do it differently in training and in real use. A **pipeline** keeps all the steps and the model in one object.

![One pipeline from raw row to prediction](images/pipeline.png)

One `pipeline.fit(X_train, y_train)` call goes from raw rows to a trained model. The pipeline also gives a sensible answer for a row with a missing bill and a payment method it has never seen.

## Do new features help?

I added three columns: time as a customer in groups, the number of extra services, and the average paid per month. I compared 25 cross-validation scores with and without them.

| Model | Without | With 3 new features | Gain | Better in |
|---|---|---|---|---|
| Logistic regression | 0.6678 | 0.6703 | +0.0025 | 14 of 25 |
| Gradient boosting | 0.6792 | 0.6788 | -0.0005 | 12 of 25 |

That is close to a coin flip, so I left them out. The original columns already hold this information.

## Data leakage on purpose

**Data leakage** means that the model gets information in training that it won't have in real use.

**Leak 1: scaling before splitting.** The fake improvement was 0.0000. With thousands of rows, the average barely changes, and it says nothing about the answers. It is still bad practice.

**Leak 2: a column made from the answers.** I added the share of leavers among customers with the same profile. Most profiles belong to one customer only, so the column is that customer's own answer.

![How the leak happens](images/leak.png)

| Version (logistic regression) | Promised by cross-validation | Real, on new customers |
|---|---|---|
| No profile | 0.667 | 0.642 |
| Profile, with leak | **0.963** | **0.493** |
| Profile, fixed | 0.668 | 0.639 |

The fix is a `TargetEncoder` inside the pipeline. In training, it works out each customer's number from other customers only.

## Why does the model say a customer will leave?

**SHAP** splits a prediction into one part per column, pushing towards leaving or towards staying.

![The strongest columns, and the explanation for one customer](outputs/chart2_shap.png)

The top five drivers of churn:

1. **Contract:** month-to-month pushes towards leaving, a two-year contract strongly towards staying.
2. **Time as a customer:** the first 10 months are the riskiest.
3. **Monthly bill:** bills above about 90 push towards leaving.
4. **Internet type:** fibre pushes towards leaving.
5. **Online security:** internet customers without this service are more likely to leave.

This shows what the model uses, not what causes people to leave.

## What I learned

- Keep every step that learns from data inside the pipeline, and cross-validate the whole pipeline.
- A score that suddenly becomes much better is a warning sign, not a success.
- Measure new features before keeping them. Mine sounded useful and weren't.

## Run it yourself

You need [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone https://github.com/Chere2016/ml-engineering-mlops.git
cd ml-engineering-mlops/02-leak-free-pipeline
uv sync
mkdir -p data
curl -L -o data/telco_churn.csv https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
```

Then open the notebook and run all cells. It takes about a minute.

## Skills used

scikit-learn pipelines, imputation, feature engineering, target encoding, finding and fixing data leakage, XGBoost and SHAP.
