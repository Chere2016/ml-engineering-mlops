# Predicting which customers will leave

I trained four kinds of model on 7,043 telecom customers to predict who will leave (churn), and chose the decision threshold from what each mistake costs. The work is in [notebooks/01_churn_models.ipynb](notebooks/01_churn_models.ipynb), with a comment on every line of code.

**Result:** on unseen customers, the final model finds 320 of the 374 who left (86%) and cuts the cost per customer from 133 to 67, under the cost assumptions below.

![Precision-recall curve and cost for each threshold](outputs/chart2_threshold.png)

## The problem

When a customer leaves a company, it is called **churn**. If the company knows who is likely to leave, it can send them an offer in time. Offers cost money too, so it can't send one to everybody.

The model looks at what is known about a customer and gives a chance of leaving, for example 70%. If the chance is high enough, the customer gets an offer.

```mermaid
flowchart LR
    A[Customer table] --> B[Clean]
    B --> C[Split into 3 parts]
    C --> D[Train and compare<br>4 kinds of model]
    D --> E[Tune<br>gradient boosting]
    E --> F[Choose the threshold<br>from the cost]
    F --> G[Test once]
```

## The data

Telco Customer Churn is a sample dataset from IBM about a made-up phone and internet company. Each row is one customer.

| Group | Examples |
|---|---|
| The person | senior citizen, partner, dependents |
| Services | phone, internet type, tech support, streaming |
| Contract and bills | months as a customer, contract type, monthly bill |
| **The answer** | **Churn: did the customer leave?** |

The contract type and the time as a customer already say a lot:

| Customers | Share who left |
|---|---|
| Month-to-month contract | 42.7% |
| One-year contract | 11.3% |
| Two-year contract | 2.8% |
| First 12 months as a customer | 47.4% |
| More than 48 months as a customer | 9.5% |

The total bill was missing for 11 customers. They had just joined and had paid nothing yet, so I filled in 0.

## How I kept the test honest

| Part | Share | Used for |
|---|---|---|
| Training | 60% | the models learn from it, and I compare and tune them on it with cross-validation |
| Validation | 20% | looking at the mistakes and choosing the threshold |
| Test | 20% | one final score at the end |

- **Stratified split:** every part has the same share of customers who left (26.5%).
- **5-fold cross-validation:** the training data is cut into 5 parts. Each model trains on 4 and is scored on the fifth, 5 times. The average is more reliable than one score.
- **Pipeline:** the scaling and the text-to-number step learn only from the training data, so nothing leaks from the other parts.

## The four models in simple words

The pictures follow **one real customer** through each trained model: 2 months with the company, a month-to-month contract and fibre internet. This customer did leave. Here a model says "leaves" when the chance is 50% or more.

**Baseline:** always says "stays". It learns nothing, and a useful model must beat it.

![The baseline gives every customer the same answer](images/model1_baseline.png)

**Logistic regression:** gives every column a weight, adds them up, and turns the sum into a chance between 0 and 1. It is fast and easy to explain, but it can miss complicated patterns.

![Logistic regression adds points and turns them into a chance](images/model2_logistic_regression.png)

The last two models are built from **decision trees**. A tree asks yes/no questions until it reaches an answer. This is a small example tree that I trained on the same data.

![One small decision tree with two questions](images/decision_tree.png)

**Random forest:** 300 deep trees, each built on a random part of the data. Their votes are averaged. The trees are independent of each other.

![Random forest: 300 trees vote](images/model3_random_forest.png)

**Gradient boosting (XGBoost):** small trees built one after the other. Each new tree corrects the mistakes of the ones before. It often works best on tables, but it needs tuning.

![Gradient boosting: each tree corrects the ones before](images/model4_gradient_boosting.png)

| Model | How it decides | Chance for this customer |
|---|---|---|
| Baseline | always the same answer | 0% |
| Logistic regression | adds points | 72% |
| Random forest | independent trees vote | 79% |
| Gradient boosting, tuned | each tree corrects the ones before | 67% |

**Tuning** means trying different settings, such as the number and depth of the trees. I tried 40 random combinations for gradient boosting.

## The metrics in simple words

| Metric | Question it answers |
|---|---|
| Accuracy | How many answers are right? |
| Precision | Of the customers the model says will leave, how many really left? |
| Recall | Of the customers who really left, how many did the model find? |
| F1 | One number that combines precision and recall |
| ROC-AUC | How often does a customer who left get a higher chance than one who stayed? |
| PR-AUC | How good are precision and recall over all thresholds? |

## Results of the models

Scores on the 1,409 validation customers, with the usual threshold of 0.5:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Baseline: always "stays" | 0.735 | 0.000 | 0.000 | 0.000 | 0.500 | 0.265 |
| Logistic regression | 0.803 | 0.658 | 0.535 | 0.590 | 0.836 | 0.642 |
| Random forest | 0.781 | 0.614 | 0.476 | 0.536 | 0.814 | 0.599 |
| Gradient boosting (XGBoost) | 0.776 | 0.597 | 0.484 | 0.535 | 0.815 | 0.605 |
| **Gradient boosting, tuned** | 0.804 | 0.673 | 0.511 | 0.581 | 0.840 | **0.650** |

I chose the model by its PR-AUC in 5-fold cross-validation on the training data: 0.679 for tuned gradient boosting and 0.667 for logistic regression. The gap is small, so logistic regression would also be a fair choice.

## Why not accuracy?

Only 26.5% of the customers left. A model that always says "stays" is right 73.5% of the time and finds nobody. Precision and recall show this, and accuracy hides it.

![Confusion matrices of the baseline and the chosen model](outputs/chart1_confusion_matrices.png)

In these tables, the rows are what happened and the columns are what the model said. The bottom left number is the most important one here: customers who left and were missed.

## Choosing the threshold

The **threshold** is the chance of leaving from which a customer gets an offer. A low threshold finds more leavers but sends more offers.

I assumed that losing a customer costs 500, an offer costs 100, and an offer always works. These are my own numbers, not company data.

**The threshold is 0.19, because losing a customer costs five times more than an offer, so it pays to contact anyone with about a 1 in 5 chance of leaving.**

## Final test

The test set was used once, after the model and the threshold were fixed.

| Precision | Recall | F1 | ROC-AUC | PR-AUC | Cost per customer |
|---|---|---|---|---|---|
| 0.473 | 0.856 | 0.609 | 0.849 | 0.670 | 67 (133 with no offers) |

About half of the 677 offers go to people who were going to stay. That is the price of missing few leavers.

## What I learned

- Tuning helped gradient boosting a lot (0.619 to 0.679). The best trees were very small, only 2 levels deep.
- The simplest real model beat the two tree models with standard settings, so a simple model is worth trying first.
- The threshold is a business decision. 0.5 is only a default.

## Run it yourself

You need [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone https://github.com/Chere2016/ml-engineering-mlops.git
cd ml-engineering-mlops/01-churn-model-evaluation
uv sync
mkdir -p data
curl -L -o data/telco_churn.csv https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
```

Then open the notebook and run all cells. It takes about a minute. The same data is also on [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).

## Skills used

scikit-learn, XGBoost, pipelines, stratified splits, cross-validation, hyperparameter tuning, and choosing metrics and thresholds for imbalanced data.
