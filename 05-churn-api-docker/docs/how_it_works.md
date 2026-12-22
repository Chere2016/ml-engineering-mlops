# How the Docker lab works, step by step

This guide explains every part of the lab in simple words. You only need to know the API from lab 04: a program that waits at a web address, takes a customer, and answers with the chance that the customer leaves.

## Contents

1. [The big picture](#1-the-big-picture)
2. [Words you need](#2-words-you-need)
3. [Step 1: copy the model out of MLflow](#3-step-1-copy-the-model-out-of-mlflow)
4. [Step 2: write the recipe (the Dockerfile)](#4-step-2-write-the-recipe-the-dockerfile)
5. [Step 3: build the image and run it](#5-step-3-build-the-image-and-run-it)
6. [Step 4: check that the box gives the same answers](#6-step-4-check-that-the-box-gives-the-same-answers)
7. [Step 5: start two boxes with docker compose](#7-step-5-start-two-boxes-with-docker-compose)
8. [Step 6: let GitHub check the box](#8-step-6-let-github-check-the-box)
9. [Docker commands you will use often](#9-docker-commands-you-will-use-often)
10. [Common mistakes](#10-common-mistakes)

## 1. The big picture

In lab 04 the API worked on my laptop, because the laptop had Python 3.12, the right packages and the lab 03 model files. Send the code to a friend and it may fail: another Python, other package versions, no model. This is the "it works on my machine" problem.

Docker solves it like a shipping container. A ship doesn't care what's inside a container; it carries the box. Docker packs the API together with everything it needs into one box, and any computer that has Docker can run that box the same way.

```
   lab 04                                  lab 05
   ------                                  ------
   my laptop                               any computer with Docker
   ├── Python 3.12                         └── the box (image)
   ├── packages (installed by uv)              ├── Linux + Python 3.12
   ├── app/ code                               ├── packages (exact versions)
   └── lab 03 model files                      ├── app/ code
                                               └── the model
```

## 2. Words you need

| Word | Meaning | Example in this lab |
|---|---|---|
| **Docker** | a program that builds and runs boxes | installed on the laptop |
| **Dockerfile** | the recipe: a list of steps to build a box | [Dockerfile](../Dockerfile) |
| **image** | the packed box. It doesn't change once built | `churn-api`, 428 MB |
| **container** | a running copy of an image. One image can run many containers | what `docker run` starts |
| **base image** | the image a recipe starts from | `python:3.12-slim` |
| **layer** | each step of the recipe adds one layer; unchanged layers are reused | the packages layer is 308 MB |
| **stage** | a part of the recipe that starts from its own base image | builder, test, runtime |
| **port mapping** | connects a door of the laptop to a door inside the container | `-p 8000:8000` |
| **volume** | a laptop folder shown inside a container | the lab 03 folder in compose |
| **registry (images)** | an online store for images, like GitHub for code | Docker Hub, GitHub's ghcr.io |

Be careful: "registry" has two meanings. The **MLflow model registry** (lab 03) stores models. An **image registry** stores Docker images.

An image is like a class in Python, and a container is like an object made from it: `churn-api` is the class, and each `docker run` makes a new object.

## 3. Step 1: copy the model out of MLflow

The box must carry its own model, without needing lab 03. So we copy the champion once into the folder `model/`:

```bash
uv run --group export python export_model.py
```

What [export_model.py](../export_model.py) does:

```
1. open lab 03's mlflow.db
2. ask "which version of churn-model has the label champion?"   -> 2
3. download version 2 into model/
4. write model/info.json: {"name": "churn-model", "version": "2", "run_id": "5e38081a..."}
```

Inside `model/`:

| File | What it is |
|---|---|
| `model.pkl` | the trained pipeline (cleaning, preparing the columns, XGBoost), 284 KB |
| `code/churn.py` | the functions the pipeline calls, for example `clean` |
| `MLmodel` | MLflow's description: package versions, input columns |
| `info.json` | the name, version and run, which the API sends back in every answer |

`--group export` means "also install MLflow for this command". MLflow is in its own group in [pyproject.toml](../pyproject.toml), so it never goes into the box.

**How the API reads the model without MLflow** ([app/model.py](../app/model.py)): MLflow saved the pipeline with **cloudpickle**, a tool that turns a Python object into a file and back. So the API:
1. adds `model/code` to `sys.path`, the list of folders where Python looks for modules, so that `churn.py` can be found;
2. opens `model.pkl` with `cloudpickle.load`.

For this to work, pandas, scikit-learn and XGBoost must be the same versions as in training. That's why [pyproject.toml](../pyproject.toml) pins them with `==`.

## 4. Step 2: write the recipe (the Dockerfile)

The [Dockerfile](../Dockerfile) has three stages. Here are the important lines.

### Stage 1: builder

```dockerfile
FROM python:3.12-slim AS builder
```
Start from the official image that has Debian Linux and Python 3.12. `slim` means without extra tools. `AS builder` gives this stage a name.

```dockerfile
COPY --from=ghcr.io/astral-sh/uv:0.11.28 /uv /bin/uv
```
Take the `uv` program out of uv's official image. The version is fixed, so every build is the same.

```dockerfile
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project \
    && find .venv -type d -name tests -prune -exec rm -rf {} +
```
- `WORKDIR /app`: all following steps happen in the folder `/app` inside the box.
- Copy only the two package lists, then install. `--locked` means exactly the versions in `uv.lock`; `--no-dev` leaves out pytest and ruff.
- The `find ... rm` part deletes the test folders that pandas, SciPy and others ship. The API never uses them, and they were 100 MB.

**Why copy the package lists before the code?** Because of layers. Docker reuses a layer if nothing it depends on has changed. If you change only `app/main.py`, Docker reuses the slow "install packages" layer, and the rebuild takes seconds instead of a minute.

### Stage 2: test

```dockerfile
FROM builder AS test
RUN uv sync --locked --no-install-project
COPY app ./app
COPY tests ./tests
COPY examples ./examples
CMD ["sh", "-c", "uv run --no-sync ruff check . && uv run --no-sync pytest -q"]
```
Start from the builder, add the dev tools, copy the code and the tests. `CMD` is the command that runs when a container starts from this image: here, the checks.

### Stage 3: runtime (the box we ship)

```dockerfile
FROM python:3.12-slim AS runtime
RUN useradd --create-home --uid 1000 app
WORKDIR /app
COPY --from=builder --chown=app:app /app/.venv /app/.venv
COPY --chown=app:app app ./app
COPY --chown=app:app model ./model
```
- A **fresh** slim image: nothing from the builder comes along, except what we copy.
- `useradd` creates a normal user called `app`.
- `COPY --from=builder` takes only the installed packages from stage 1. uv and the caches stay behind.
- `--chown=app:app` makes the user `app` the owner of the files.

```dockerfile
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 PORT=8000
USER app
EXPOSE 8000
```
- `ENV` sets environment variables. Putting `.venv/bin` first in `PATH` means `uvicorn` and `python` come from our packages. `PYTHONUNBUFFERED=1` prints logs immediately. `PORT=8000` is the default port.
- `USER app`: from here on, everything runs as the normal user, not as **root** (the administrator). If someone found a bug in the API, they could not change the system inside the box.
- `EXPOSE 8000` is a note for readers and tools. It doesn't open anything by itself.

```dockerfile
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health')"]
```
Every 30 seconds, Docker asks our `/health` from inside the container. If it fails three times in a row, the container is marked **unhealthy**. We use Python for the request because the slim image has no `curl`.

```dockerfile
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
```
Start the server. Two details:
- `--host 0.0.0.0` means "accept requests from outside the container". The default, `127.0.0.1`, would only accept requests from inside the box, and your browser could never reach it. This is the most common Docker mistake.
- `sh -c` is needed so that `${PORT}` is replaced by its value.

### The .dockerignore file

[.dockerignore](../.dockerignore) lists files that Docker never sends into a build: the local `.venv`, git history, pictures, and secret files such as `.env`. It keeps the image small and keeps secrets out of it.

## 5. Step 3: build the image and run it

```bash
docker build -t churn-api .
```
- `build`: follow the Dockerfile.
- `-t churn-api`: give the image a name (a **tag**).
- `.`: use this folder as the **build context**, the files the recipe can copy.

```bash
docker run --rm -p 8000:8000 churn-api
```
- `run`: start a container from the image.
- `--rm`: delete the container when it stops (the image stays).
- `-p 8000:8000`: laptop port 8000 → container port 8000. Without it, the API runs but nothing outside can reach it.

Open http://127.0.0.1:8000/docs: it's the same page as in lab 04, but now the API runs inside the box.

```
your browser ──► laptop port 8000 ──► container port 8000 ──► uvicorn ──► the model
```

To change a setting without rebuilding:

```bash
docker run --rm -p 9000:8000 -e CHURN_THRESHOLD=0.3 churn-api
```
Now the API is at laptop port 9000, and it sends an offer from a 30% chance.

My measurements: the container answers its first request **3.9 seconds** after starting (lab 04 needed 6.5 s, because it loaded MLflow), and it uses **132 MB** of memory.

## 6. Step 4: check that the box gives the same answers

A box can be "working" and still be wrong, for example with another scikit-learn version. So [check_api.py](../check_api.py):

1. picks 500 random customers from the raw data,
2. sends each one to the running container,
3. loads the champion straight from the MLflow registry and computes the chances itself,
4. compares.

```bash
uv run --group export python check_api.py --url http://127.0.0.1:8000
```

Result: biggest difference 0.0000, different offers 0.

**What went wrong first.** My first version said one offer was different. The bug was in my check: the API decides with the exact chance (for example 0.18996, no offer) and only rounds the number it sends back (0.19). My check compared the rounded number with 0.19 and said "offer". Lesson: when a check fails, first check the checker.

The same script will check the deployed API later: only `--url` changes.

## 7. Step 5: start two boxes with docker compose

`docker run` starts one container. **docker compose** reads a file, [compose.yaml](../compose.yaml), and starts several containers together.

```bash
export LAB3_DIR=$(realpath ../03-experiment-tracking-mlflow)
docker compose up --build
```

| Service | Image | Laptop address | What it shows |
|---|---|---|---|
| `api` | built from our Dockerfile | http://127.0.0.1:8000/docs | the API |
| `mlflow` | the official `ghcr.io/mlflow/mlflow:v3.18.2` | http://127.0.0.1:5001 | lab 03's runs and models |

Why put MLflow next to the API? Every answer names the run that trained the model (`5e38081a...`). With MLflow next to it, you can open that run and see how the model was made: "boosting tuned", its settings, and a PR-AUC of 0.679.

Some lines of compose.yaml:

```yaml
    ports:
      - "5001:5000"
```
Laptop port 5001 → container port 5000. 5000 is often already used by your own `mlflow ui`.

```yaml
    volumes:
      - "${LAB3_DIR}:${LAB3_DIR}:ro"
```
A **volume** shows a laptop folder inside the container. `ro` means read-only: the container can read lab 03's records but can't change them. The folder appears at the same path as on the laptop, because `mlflow.db` stores the full path of every model file.

`export LAB3_DIR=...` sets that path for the current terminal. `realpath` turns `../03-...` into a full path such as `/media/.../03-experiment-tracking-mlflow`.

`Ctrl+C` stops both containers. `docker compose down` removes them.

## 8. Step 6: let GitHub check the box

The [workflow](../../.github/workflows/checks.yml) has a job for this lab. On every push, GitHub's computer:

```
1. builds the test stage and runs ruff and pytest inside it
2. writes a stand-in model (the real one is never in git)
3. builds the runtime image
4. starts it and waits until /health answers
5. sends the example customer to /predict
6. checks that the image is under 500 MB
```

The stand-in model ([ci/make_demo_model.py](../ci/make_demo_model.py)) is a scikit-learn `DummyClassifier`. It ignores the customer and always says 25%. Its answers mean nothing; it only proves that the box builds, starts, loads a model folder and answers. Never deploy an image built with it.

## 9. Docker commands you will use often

| Command | What it does |
|---|---|
| `docker images` | list the images on this computer |
| `docker ps` | list the running containers (`-a` also shows stopped ones) |
| `docker logs <name>` | show what a container printed |
| `docker exec -it <name> sh` | open a terminal inside a running container |
| `docker stop <name>` | stop a container |
| `docker rm <name>` | delete a stopped container |
| `docker rmi <image>` | delete an image |
| `docker history churn-api` | show the layers of an image and their sizes |
| `docker system df` | how much disk space Docker uses |

## 10. Common mistakes

- **The server listens on 127.0.0.1 inside the container.** It runs, but the browser can't reach it. Use `--host 0.0.0.0`.
- **Forgetting `-p 8000:8000`.** The container works, but no laptop port leads to it.
- **"port is already allocated".** Another program already uses that laptop port. Choose another one, for example `-p 8080:8000`.
- **Copying all the code before installing the packages.** Every code change then reinstalls all the packages. Copy the package lists first.
- **Running as root.** It works, but any bug is more dangerous. Add a normal user.
- **Secrets in the image.** Anyone who has the image can read every file in it. Keep `.env` and keys out with `.dockerignore`, and pass secrets as settings when the container starts.
- **Different package versions than in training.** The model may fail to load, or load and give slightly different answers. Pin the versions and compare the answers.
- **Forgetting `export_model.py`.** The build stops at `COPY model ./model`, because the folder doesn't exist.
- **Saving data inside a container.** Files written inside a container are lost when the container is removed (`docker stop` only pauses it; `docker rm` or `--rm` deletes it). Keep data in a volume. Our API doesn't write files, so that's fine here.
