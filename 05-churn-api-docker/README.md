# Churn API in Docker

The churn prediction API from my [previous lab](../04-churn-prediction-api), packed into a **Docker image** together with its model, so it runs the same way on any computer that has Docker.

**Result:** a 428 MB image that starts in 3.9 seconds and uses 132 MB of memory. For 500 real customers, its answers match the original model in the MLflow registry exactly. On every push, GitHub builds the image, runs the tests inside it, starts it and sends it a request.

![From the MLflow registry to a running container](images/build_and_run.png)

## Why Docker?

In the previous lab, the API only ran on my laptop, because the laptop had everything it needs: the right Python version, the right packages, and the model files from [lab 03](../03-experiment-tracking-mlflow). Another computer would need all of that set up by hand, and a small difference, such as another version of scikit-learn, can break the model or quietly change its answers.

**Docker** packs the API with everything it needs into one file, the **image**: a small Linux system, Python 3.12, the exact packages, the code and the model. Any computer with Docker can run it. A running copy of an image is a **container**, and one image can run as many containers as needed.

| Word | Meaning |
|---|---|
| **Dockerfile** | the recipe: the steps to build the image |
| **image** | the packed box that the recipe makes. It doesn't change |
| **container** | a running copy of an image |
| **layer** | each step of the recipe adds one layer. Docker reuses layers that haven't changed, so rebuilding is fast |
| **port mapping** | `-p 8000:8000` connects a door on the laptop to a door inside the container |

## The model goes inside the image

The image must not depend on lab 03 being on the computer. So [export_model.py](export_model.py) asks the MLflow registry once which version is the champion (version 2), and copies that version into the folder `model/`. The Dockerfile then copies `model/` into the image.

So one image holds one exact version of the code and one exact version of the model. To use a new model, you export it and build a new image. To go back, you start the previous image again.

Inside the image there's no MLflow at all. The API reads the model file directly with cloudpickle, the tool MLflow used to save it. That keeps the image smaller and makes the start faster:

| | Lab 04 (MLflow, on the laptop) | This lab (Docker image) |
|---|---|---|
| Size of the installed packages | 818 MB | 308 MB |
| Time from start to the first answer | 6.5 s | 3.9 s |

The model was trained with pandas 3.1.2, scikit-learn 1.10.0 and XGBoost 3.4.1, so [pyproject.toml](pyproject.toml) pins exactly those versions.

## One Dockerfile, three stages

![The three stages of the Dockerfile](images/dockerfile_stages.png)

The [Dockerfile](Dockerfile) is a **multi-stage** build. Each stage starts from a base image, and only the last one is shipped:

1. **builder** installs the packages with uv into a folder `.venv`, exactly as listed in `uv.lock`.
2. **test** adds pytest and ruff to the builder, plus the code and the tests, and runs the checks. CI uses this stage.
3. **runtime** starts again from a clean, slim Python image and copies in only `.venv`, the code and the model. uv, the tests and the build tools stay behind.

The runtime image also:
- runs the server as a normal user called `app`, not as root (the administrator), so a bug in the API can't change the system inside the container;
- has a **health check**: every 30 seconds Docker asks `/health`, and marks the container unhealthy if it stops answering;
- reads the port from the setting `PORT`, because some hosting services choose the port themselves.

## Making it small

The goal was an image under 500 MB.

| Step | Image size |
|---|---|
| First working version | 525 MB |
| Delete the `tests` folders that pandas, SciPy and other packages ship | **428 MB** |

What's left: 308 MB of packages (the biggest are SciPy 108 MB with its libraries, NumPy 50 MB, pandas 39 MB, scikit-learn 36 MB and XGBoost 24 MB), 120 MB for Linux and Python, 0.3 MB for the model and 0.02 MB for the code. The [.dockerignore](.dockerignore) file keeps the local `.venv`, git history, pictures and any secret files out of the build.

## Is the model in the box really the same model?

Packing a model can change it without any error: a different package version, a missing file, a setting. So [check_api.py](check_api.py) sends 500 random real customers to the running container, one at a time like real callers, and compares every answer with the champion loaded straight from the MLflow registry.

```
API:                http://127.0.0.1:8055  (model version 2)
customers sent:     500 in 9.2 s (18 ms each)
biggest difference: 0.0000
different offers:   0
result:             the API matches the original model
```

My first version of this check reported one different offer. The mistake was in the check, not in the API: the API decides with the exact chance and only rounds the number it sends back, while my check compared the rounded number. One customer had a chance just under 0.19 that rounds to 0.19.

## Two containers with docker compose

![docker compose runs the API and the MLflow screen](images/compose.png)

[compose.yaml](compose.yaml) starts two containers with one command: the API, and the official MLflow image showing the lab 03 records. Every answer from the API names the MLflow run that trained the model, and in the MLflow screen next to it you can look up that run: the "boosting tuned" model, its settings, and its PR-AUC of 0.679.

The lab 03 folder is shared into the MLflow container **read-only**, so the container can't change the records. It's shared at the same path it has on the laptop, because `mlflow.db` remembers the model files by their full path.

## Checks on GitHub

On every push, a job in the [workflow](../.github/workflows/checks.yml):

1. builds the **test** stage and runs ruff and the 16 tests inside it (the one test that needs the real model is skipped);
2. writes a stand-in model with [ci/make_demo_model.py](ci/make_demo_model.py), because the real model is never stored in git;
3. builds the **runtime** image, starts it, waits for `/health`, and sends the example customer to `/predict`;
4. fails if the image is 500 MB or larger.

## Deployment

The image is ready for any service that runs containers: it holds its own model, needs no other files, and reads its port from the setting `PORT`, as most hosting services expect. I haven't put it on a public address yet. When I do, `check_api.py --url <address>` will run the same 500-customer comparison against it.

## Project files

| File | What it does |
|---|---|
| [Dockerfile](Dockerfile) | the recipe for the image, in three stages |
| [.dockerignore](.dockerignore) | files that never go into the image |
| [compose.yaml](compose.yaml) | starts the API and the MLflow screen together |
| [export_model.py](export_model.py) | copies the champion model out of the lab 03 registry into `model/` |
| [check_api.py](check_api.py) | compares a running API with the original model, for 500 customers |
| [app/](app) | the API: the same as lab 04, except [app/model.py](app/model.py), which reads `model/` |
| [tests/](tests) | the API tests, plus tests for loading a model folder |
| [ci/make_demo_model.py](ci/make_demo_model.py) | a stand-in model, so CI can build the image |
| [docs/how_it_works.md](docs/how_it_works.md) | a step-by-step explanation of every part |

## Run it yourself

You need [Docker](https://docs.docker.com/engine/install/), [uv](https://docs.astral.sh/uv/getting-started/installation/), and the model registry from lab 03: run that lab's notebook first.

**1. Copy the champion model into this lab:**

```bash
cd ml-engineering-mlops/05-churn-api-docker
uv run --group export python export_model.py
```

**2. Build the image and start a container:**

```bash
docker build -t churn-api .
docker run --rm -p 8000:8000 churn-api
```

Open http://127.0.0.1:8000/docs. `Ctrl+C` stops the container.

**3. Check it against the original model**, in a second terminal. It needs the raw data file:

```bash
mkdir -p data
curl -L -o data/telco_churn.csv https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
uv run --group export python check_api.py
```

**4. Run the tests inside Docker:**

```bash
docker build --target test -t churn-api-test .
docker run --rm churn-api-test
```

**5. Start the API and the MLflow screen together:**

```bash
export LAB3_DIR=$(realpath ../03-experiment-tracking-mlflow)
docker compose up --build
```

The API is at http://127.0.0.1:8000/docs and MLflow at http://127.0.0.1:5001. Stop with `Ctrl+C`, then remove the containers with `docker compose down`.

| Setting | Default | What it changes |
|---|---|---|
| `CHURN_THRESHOLD` | `0.19` | the chance from which an offer is sent |
| `PORT` | `8000` | the port inside the container |
| `MODEL_DIR` | `/app/model` | where the model folder is inside the container |
| `API_PORT` | `8000` | the laptop port of the API, in docker compose |

A setting can be changed without rebuilding, for example `docker run -e CHURN_THRESHOLD=0.3 -p 8000:8000 churn-api`.

## What I learned

- An image should carry one exact version of the code and of the model, so a deployment can be repeated or undone.
- The packages in the image must match the ones the model was trained with. Pin them.
- Only ship what is needed: a multi-stage build leaves the tools behind, and that also leaves out MLflow, which the API doesn't use.
- Don't trust that packing changed nothing: compare the answers with the original model.
- Check the checker: my first comparison was wrong, not the API.

## Skills used

Docker, multi-stage builds, docker compose, GitHub Actions, uv, FastAPI, MLflow model registry, and pytest.
