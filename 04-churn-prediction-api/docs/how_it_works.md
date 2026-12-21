# How the churn prediction API works, step by step

This guide explains every part of the API in the order I built it, for someone who knows Python but has never built an API.

## Contents

1. [The big picture](#1-the-big-picture)
2. [Words you need](#2-words-you-need)
3. [Step 1: describe the input with Pydantic](#3-step-1-describe-the-input-with-pydantic)
4. [Step 2: load the model from the registry](#4-step-2-load-the-model-from-the-registry)
5. [Step 3: build the API with FastAPI](#5-step-3-build-the-api-with-fastapi)
6. [Step 4: run it with Uvicorn](#6-step-4-run-it-with-uvicorn)
7. [Step 5: test it with pytest](#7-step-5-test-it-with-pytest)
8. [Step 6: load-test it with Locust](#8-step-6-load-test-it-with-locust)
9. [Common mistakes](#9-common-mistakes)

## 1. The big picture

The three labs before this one built a model, put it in one pipeline, and saved it in the MLflow registry with the name `churn-model@champion`. This lab puts it behind a web address:

```
another program ──(customer as JSON)──► API ──► champion model
                ◄──(chance of leaving)──
```

The API does not train anything. It loads the saved model once, when it starts, and uses it for every request.

## 2. Words you need

| Word | Meaning |
|---|---|
| API | a way for programs to talk to each other. Here: a web address that answers questions |
| Endpoint | one address of the API, such as `/predict` |
| Request | the message a program sends to the API |
| Response | the answer the API sends back |
| JSON | the text format for the data, for example `{"tenure": 2}` |
| GET / POST | GET asks for information, POST sends data to be processed |
| Status code | a number that says how it went: 200 success, 422 wrong input, 503 not ready |
| Server | the program that waits for requests and answers them |
| Worker | one copy of the API running in its own process |
| Latency | how long one answer takes |
| Throughput | how many answers per second |

## 3. Step 1: describe the input with Pydantic

File: [app/schemas.py](../app/schemas.py)

The API must refuse bad input before it reaches the model. **Pydantic** checks data against a description:

```python
class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tenure: int = Field(ge=0, le=120)
    Contract: Literal["Month-to-month", "One year", "Two year"]
    MonthlyCharges: float = Field(gt=0, le=1000)
```

| Rule | Meaning | Refused example |
|---|---|---|
| `int` | must be a whole number | `"two"` |
| `Field(ge=0, le=120)` | between 0 and 120 (greater or equal, less or equal) | `-1` |
| `Literal[...]` | only these exact values | `"Weekly"` |
| `Field(gt=0)` | greater than 0 | `0` |
| `extra="forbid"` | no fields that are not listed | `"tenur": 5` |

Every field of the raw data file is listed. `customerID` is optional: the model doesn't use it, but the answer sends it back so the caller can match answers to customers.

`Prediction` and `Health` describe the answers in the same way. FastAPI uses all three to build the `/docs` page.

## 4. Step 2: load the model from the registry

File: [app/model.py](../app/model.py)

```python
version = mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{version.version}")
```

1. Ask the registry which version the alias `champion` points to. Today it is version 2.
2. Load **that exact version by its number**.

Why not load `@champion` directly? If someone moved the alias between the two lines, the API would report one version and use another. Loading by number makes the model and its reported version always match.

The settings come from **environment variables**, values that are set outside the code:

```python
MODEL_ALIAS = os.environ.get("MODEL_ALIAS", "champion")
```

This reads the variable `MODEL_ALIAS` and uses `"champion"` if it isn't set. So the same code can serve a different model on another computer without being changed. This matters in the next lab, where the API runs inside Docker.

`LoadedModel` keeps the model together with its name, version and run ID.

## 5. Step 3: build the API with FastAPI

File: [app/main.py](../app/main.py)

### Loading once at start-up

```python
@asynccontextmanager
async def lifespan(app):
    try:
        app.state.loaded = loader()
    except Exception:
        app.state.loaded = None
    yield
```

The code before `yield` runs once, when the server starts. Loading the model takes about a second, so doing it for every request would make every answer a second slower.

If loading fails, for example because the registry file is missing, the API still starts. `/health` then answers 503, so the problem is easy to see.

### The health check

```python
@app.get("/health", response_model=Health)
def health(request: Request):
```

`@app.get("/health")` connects the address to the function. Other systems, such as Docker or a cloud platform, call this address regularly to check that the API is alive.

### The prediction

```python
@app.post("/predict", response_model=Prediction)
def predict(customer: Customer, request: Request):
    row = pd.DataFrame([customer.model_dump()])
    probability = float(loaded.model.predict_proba(row)[0, 1])
```

1. `customer: Customer` makes FastAPI check the request with Pydantic **before** the function runs. A bad request never gets here.
2. `customer.model_dump()` turns the customer into a dictionary, and `pd.DataFrame([...])` turns that into a table with one row and the same column names as the raw data.
3. The pipeline from lab 02 cleans, prepares and predicts.
4. `[0, 1]` means the first row and the second column, the chance of leaving.
5. `send_offer` compares the chance with the threshold of 0.19 from lab 01.

### Why `create_app(loader=...)`?

The app is built by a function that takes the loading function as input. The real app uses `load_champion`, and the tests pass a function that gives a fake model. This is called **dependency injection**: the code that needs something receives it from outside, so it can be swapped.

## 6. Step 4: run it with Uvicorn

FastAPI describes the API, and **Uvicorn** is the server that receives the requests:

```bash
uv run uvicorn app.main:app --port 8000
```

`app.main:app` means "in the file `app/main.py`, use the variable `app`". Then:

- http://127.0.0.1:8000/health shows the health check.
- http://127.0.0.1:8000/docs shows the interactive page. Click `/predict`, **Try it out**, then **Execute** to send the example customer.

`127.0.0.1` means "this computer", and `8000` is the door number (port) the API listens on.

## 7. Step 5: test it with pytest

Files: [tests/conftest.py](../tests/conftest.py), [tests/test_api.py](../tests/test_api.py)

### The fake model

```python
class FakeModel:
    def predict_proba(self, rows):
        return np.array([[0.38, 0.62]] * len(rows))
```

It always says 62%. The tests check the **API**: the input checks, the status codes and the shape of the answer. A fake model makes the result known in advance, and the tests run without the data, without MLflow, and in under a second. The real model was tested in the earlier labs, and I compared the running API with it separately.

### The test client

```python
with TestClient(create_app(loader=lambda: fake_model)) as test_client:
```

`TestClient` sends requests to the app directly, without starting a server. The `with` block runs the start-up code, which "loads" the fake model.

### One test, six bad values

```python
@pytest.mark.parametrize(("field", "bad_value"), [("tenure", -1), ("Contract", "Weekly"), ...])
def test_invalid_values_are_refused(client, customer, field, bad_value):
```

`parametrize` runs the same test once for each pair, so one function checks six kinds of bad input.

Run the tests:

```bash
uv run pytest
```

## 8. Step 6: load-test it with Locust

File: [locustfile.py](../locustfile.py)

```python
class ApiUser(HttpUser):
    wait_time = between(0.1, 0.5)

    @task
    def predict(self):
        self.client.post("/predict", json=CUSTOMER)
```

Each simulated user sends a prediction, waits 0.1 to 0.5 seconds, and repeats. The command starts 50 of them, 10 more every second (`-u 50 -r 10`), for 45 seconds (`-t 45s`).

### What I found

| Setup | Requests per second | p95 |
|---|---|---|
| 1 user, 1 worker | 3.1 | 34 ms |
| 50 users, 1 worker | 24.3 | 2,400 ms |
| 50 users, 4 workers | 83.5 | 560 ms |
| 50 users, 8 workers | 126.6 | 240 ms |

One answer takes about 28 ms. With 50 users and one worker, each request waits for the ones before it, like a supermarket with one open checkout.

My first guess was that the number libraries started too many threads and fought each other. I limited them to one thread, and nothing changed. The real reason: Python runs one piece of Python code at a time in each process, so one worker can only do one prediction at a time. Starting more workers (`--workers 8`) opens more checkouts.

**p95** means that 95% of the answers came faster than this. The average would hide the users who waited longest.

## 9. Common mistakes

| Mistake | What happens | What this API does |
|---|---|---|
| Loading the model inside `/predict` | every answer is about a second slower | loads once at start-up |
| No input checks | bad values give confident nonsense | Pydantic refuses them with 422 |
| Ignoring unknown fields | a typo such as `tenur` is silently dropped | `extra="forbid"` refuses it |
| Not saying which model answered | wrong answers can't be traced | every answer has name, version and run ID |
| Testing with the real model only | slow tests that need data and MLflow | a fake model for API tests |
| Reporting only the average time | the slowest users are hidden | reports the median and p95 |
| Guessing why it is slow | time spent fixing the wrong thing | measured first, and the first guess was wrong |
