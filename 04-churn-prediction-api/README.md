# Churn prediction API

A web API that serves the churn model from my [experiment tracking lab](../03-experiment-tracking-mlflow). Any program can send it one customer and get back the chance that the customer leaves, whether to send them an offer, and which model version gave the answer.

**Result:** 13 tests pass. Under load from 50 users at once, the API answered 127 requests per second with 8 workers, and 95% of the answers came within 240 ms. No request failed.

![How a prediction request flows through the API](images/architecture.png)

## Why an API?

A model in a notebook only helps the person who runs the notebook. The company's website, apps and customer service tools are written in other languages and run on other computers. An **API** (application programming interface) gives them one address to send a question to, over the same kind of web connection a browser uses. They don't need to know Python, scikit-learn or MLflow.

## What it does

| Address | Method | What it does |
|---|---|---|
| `/health` | GET | says whether a model is loaded, and which version |
| `/predict` | POST | takes one customer and sends back the prediction |
| `/docs` | GET | an interactive page, made automatically, to read about and try the API |

**GET** asks for information, and **POST** sends data to be processed.

## Example

Request, with the customer from [examples/customer.json](examples/customer.json):

```bash
curl -X POST http://127.0.0.1:8000/predict \
     -H "Content-Type: application/json" \
     -d @examples/customer.json
```

Answer:

```json
{
  "customerID": "3668-QPYBK",
  "churn_probability": 0.2834,
  "send_offer": true,
  "threshold": 0.19,
  "model": {"name": "churn-model", "version": "2", "run_id": "5e38081a19624b59b0bf642431ce0cce"}
}
```

The customer has a 28% chance of leaving. That is above the threshold of 19% chosen in [lab 01](../01-churn-model-evaluation), so the API recommends an offer. In the real data, this customer did leave.

Every answer names the model version, so a wrong prediction can always be traced back to the exact model and the run that trained it.

## Checking the input

**Pydantic** checks every field before the model sees it. A request with a negative tenure and an unknown contract type gets error **422** and a clear message for each field:

```json
{"detail": [
  {"loc": ["body", "tenure"], "msg": "Input should be greater than or equal to 0", "input": -5},
  {"loc": ["body", "Contract"], "msg": "Input should be 'Month-to-month', 'One year' or 'Two year'", "input": "Weekly"}
]}
```

Missing fields and unknown fields, such as the typo `tenur`, are refused too. Without these checks, a bad value could reach the model and give a confident but meaningless answer.

![The interactive /docs page](images/docs_page.png)

## Tests

The tests use a **fake model** that always answers 62%. They check the API, not the model, so they run in under a second and don't need the data or MLflow. They also run on GitHub on every push.

| Test | Checks that |
|---|---|
| health reports the model | `/health` answers 200 with the model version |
| predict valid customer | a valid customer gets a chance, a decision and the version |
| model gets every raw column | the pipeline receives one row with all the raw columns |
| customer ID is optional | a customer without an ID still gets an answer |
| invalid values are refused (6 cases) | bad values get 422 and the error names the field |
| missing field is refused | a request without `Contract` gets 422 |
| unknown field is refused | a typo such as `tenur` gets 422 |
| without a model the API says so | if loading fails, the API starts and answers 503 |

I also checked the running API against the champion model loaded directly in Python. For 5 real customers, the chances matched to 4 decimals.

## Load test

**Locust** pretended to be many users at once. Each user sent a prediction, waited 0.1 to 0.5 seconds, and sent the next one, for 45 to 60 seconds. A **worker** is one copy of the API running in its own process.

| Setup | Requests | Failures | Requests per second | Median | p95 |
|---|---|---|---|---|---|
| 1 user, 1 worker | 139 | 0 | 3.1 | 28 ms | 34 ms |
| 50 users, 1 worker | 1,082 | 0 | 24.3 | 1,600 ms | 2,400 ms |
| 50 users, 4 workers | 3,736 | 0 | 83.5 | 270 ms | 560 ms |
| 50 users, 8 workers | 5,668 | 0 | 126.6 | 49 ms | 240 ms |

**p95** means that 95% of the answers came faster than this. It shows what the slower users experience, which the average hides.

![Load test results](outputs/load_test.png)

A single prediction takes about 28 ms, so the API itself is quick. With 50 users and one worker, requests wait in a queue. Python runs one piece of Python code at a time in each process, so more threads don't help. That was my first idea, and limiting the threads changed nothing. More workers do help, because each one is a separate process with its own queue.

Most of the time of one prediction is spent preparing the data (12 ms of 12.5 ms in my measurement). The XGBoost model needs only 0.3 ms.

The tests ran on my laptop (Intel i7-14700HX, 28 threads), with Locust on the same machine. A real server would give different numbers.

## Project files

| File | What it does |
|---|---|
| [app/schemas.py](app/schemas.py) | the shape of the input and the answers, with the rules for every field |
| [app/model.py](app/model.py) | asks the MLflow registry for the champion and loads it |
| [app/main.py](app/main.py) | the API: `/health` and `/predict` |
| [tests/](tests) | the tests and the fake model |
| [locustfile.py](locustfile.py) | the simulated users for the load test |
| [summarize_load_tests.py](summarize_load_tests.py) | turns the load test results into the table and chart |
| [docs/how_it_works.md](docs/how_it_works.md) | a step-by-step explanation of every part |

## Run it yourself

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), and the model registry from lab 03. Run that lab's notebook first. The API finds the registry in the folder next to this one.

```bash
cd ml-engineering-mlops/04-churn-prediction-api
uv sync
uv run uvicorn app.main:app --port 8000
```

Open http://127.0.0.1:8000/docs, click `/predict`, then **Try it out** and **Execute**.

The tests don't need the model:

```bash
uv run pytest
```

The load test, in a second terminal while the API runs:

```bash
uv run locust -f locustfile.py --headless -u 50 -r 10 -t 45s --host http://127.0.0.1:8000 --csv outputs/load_test/one_worker
uv run python summarize_load_tests.py
```

Start the API with `--workers 4` or `--workers 8` to compare.

| Setting | Default | What it changes |
|---|---|---|
| `MLFLOW_TRACKING_URI` | the `mlflow.db` of lab 03 | where the model registry is |
| `MODEL_NAME` | `churn-model` | the model name in the registry |
| `MODEL_ALIAS` | `champion` | which version to load |
| `CHURN_THRESHOLD` | `0.19` | the chance from which an offer is sent |

## What I learned

- Check the input at the door. Bad values should get a clear error, not a quiet wrong answer.
- Load the model once at start-up, never once per request.
- A fast model can still give a slow API: under load, the waiting time is in the queue. Measure before guessing, because my first guess was wrong.
- Test the API with a fake model, and check the real model separately.

## Skills used

FastAPI, Pydantic, Uvicorn, pytest, Locust, MLflow model registry, and scikit-learn pipelines.
