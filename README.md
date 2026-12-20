# Machine learning engineering

The second track of my path to becoming a machine learning, computer vision and AI engineer. The first one is ML foundations. Here I work with models as they are used in a job: choosing the right metric, building data pipelines, tracking experiments, and putting a model into use.

| Lab | What it shows | Main result |
|---|---|---|
| [01. Churn model evaluation](01-churn-model-evaluation) | Comparing models with the right metric and choosing a threshold from the cost of mistakes | Finds 86% of the customers who leave and halves the cost per customer, under stated cost assumptions |

![Precision-recall curve and cost for each threshold](01-churn-model-evaluation/outputs/chart2_threshold.png)

## Run a lab

Each lab folder runs on its own. You need [uv](https://docs.astral.sh/uv/getting-started/installation/). The data is not in this repo. Each lab's README says how to get it.

## Tools

Python, pandas, scikit-learn, XGBoost, matplotlib and uv.
