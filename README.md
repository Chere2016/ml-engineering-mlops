# Machine learning engineering

[![checks](https://github.com/Chere2016/ml-engineering-mlops/actions/workflows/checks.yml/badge.svg)](https://github.com/Chere2016/ml-engineering-mlops/actions/workflows/checks.yml)

The second track of my path to becoming a machine learning, computer vision and AI engineer. The first one is ML foundations. Here I work with models as they are used in a job: choosing the right metric, building data pipelines, tracking experiments, and putting a model into use.

| Lab | What it shows | Main result |
|---|---|---|
| [01. Churn model evaluation](01-churn-model-evaluation) | Comparing models with the right metric and choosing a threshold from the cost of mistakes | Finds 86% of the customers who leave and halves the cost per customer, under stated cost assumptions |
| [02. Leak-free pipeline](02-leak-free-pipeline) | One pipeline from raw rows to predictions, data leakage on purpose, and SHAP explanations | A leak promised 0.96 and delivered 0.49; the fixed pipeline promised 0.67 and delivered 0.64 |
| [03. Experiment tracking](03-experiment-tracking-mlflow) | Logging, comparing and registering models with MLflow | 12 tracked runs; a separate script loads the best model by its name |
| [04. Churn prediction API](04-churn-prediction-api) | Serving the champion model with FastAPI, with input checks, tests and a load test | 13 tests pass; 127 requests per second with p95 of 240 ms on a laptop |
| [05. Churn API in Docker](05-churn-api-docker) | Packing the API and its model into a slim Docker image, with docker compose and image checks in CI | 428 MB image that starts in 3.9 s; matches the registry model for 500 of 500 customers |
| [06. Monitoring and drift](06-churn-drift-monitoring) | Logging every prediction, weekly drift checks with Evidently, and a retrain step that promotes a model only if it wins | Caught exactly the 3 drifted columns with no false alarm; the retrained model won 20 of 25 rounds |

![Precision-recall curve and cost for each threshold](01-churn-model-evaluation/outputs/chart2_threshold.png)

## Run a lab

Each lab folder runs on its own. You need [uv](https://docs.astral.sh/uv/getting-started/installation/). The data is not in this repo. Each lab's README says how to get it.

## Tools

Python, pandas, scikit-learn, XGBoost, SHAP, MLflow, FastAPI, Pydantic, pytest, Locust, Evidently, SQLite, Docker, docker compose, GitHub Actions, matplotlib and uv.
