"""Find the champion model in the MLflow registry and load it.

WHAT THIS FILE DOES
-------------------
This file is the bridge between lab 03 (MLflow) and this API.
It has one job: find the best model that lab 03 saved, and load it into memory.

It runs only once, when the server starts. main.py calls load_champion(),
keeps the model it gets back, and uses that same model for every customer after that.

WHERE THE MODEL COMES FROM
--------------------------
In lab 03 we trained 12 models and MLflow saved them in two places:

    03-experiment-tracking-mlflow/
    ├── mlflow.db       a small database: the list of runs, model names and versions
    └── mlartifacts/    the saved model files themselves

In the registry, the model called "churn-model" has two versions.
We put a label (an "alias") called "champion" on version 2.
"champion" means: this is the version the company uses now.

So load_champion() does three steps:

    1. open mlflow.db                     -> mlflow.set_tracking_uri(...)
    2. ask "which version is champion?"   -> get_model_version_by_alias(...)  -> answer: 2
    3. load version 2 from mlartifacts/   -> mlflow.sklearn.load_model(...)

What we get back is the whole pipeline from lab 03: the cleaning, the preparation
of the columns, and the tuned XGBoost model, all in one object.
It has a predict_proba method, the same one we used in lab 01.

WHY WE ASK FOR "champion" AND NOT "version 2"
---------------------------------------------
If one day we train a better model (version 3), we only move the "champion" label
to version 3 in MLflow and restart the server. We don't change any code here.

THE SETTINGS AT THE TOP (environment variables)
-----------------------------------------------
An environment variable is a setting you give a program from the terminal when you
start it, without changing the code. Example:

    CHURN_THRESHOLD=0.30 uv run uvicorn app.main:app --port 8000

os.environ.get("CHURN_THRESHOLD", "0.19") means:
"use the value from the terminal if there is one, otherwise use 0.19".

    TRACKING_URI   where mlflow.db is ("sqlite:///" means "a database file at this path")
    MODEL_NAME     the model's name in the registry: churn-model
    MODEL_ALIAS    which label to load: champion
    THRESHOLD      the chance of leaving from which we send an offer: 0.19.
                   It comes from lab 01: a missed leaver costs 500, an offer costs 100.

Path(__file__).resolve().parents[2] finds the lab 03 folder, starting from this file:

    this file:   2-ml-engineer/04-churn-prediction-api/app/model.py
    parents[0] = app/
    parents[1] = 04-churn-prediction-api/
    parents[2] = 2-ml-engineer/          then we add "03-experiment-tracking-mlflow"

THE LoadedModel BOX
-------------------
load_champion() gives back the model plus three facts about it: its name, its version
and the MLflow run that trained it. @dataclass is a short way to write a class that
only holds values. The API puts these facts in every answer, so we always know
which model made a prediction.

COMMON MISTAKES
---------------
- Loading the model inside /predict: then it is loaded again for every customer,
  which is very slow. We load it once, at start-up.
- Loading "models:/churn-model@champion" in one step: if someone moves the label at
  that moment, the version we report could differ from the model we loaded.
  So we first read the version number, then load that exact number.
- Not running lab 03 first: then mlflow.db doesn't exist, and loading fails.
"""

# os reads settings from environment variables
import os

# dataclass makes a small class that only holds values
from dataclasses import dataclass

# Path builds folder and file paths
from pathlib import Path

# MLflow finds and loads the model
import mlflow

# the folder of the experiment tracking lab, next to this one
TRACKING_LAB = Path(__file__).resolve().parents[2] / "03-experiment-tracking-mlflow"
# where the MLflow records are, can be changed with an environment variable
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{TRACKING_LAB / 'mlflow.db'}")
# the name of the model in the registry
MODEL_NAME = os.environ.get("MODEL_NAME", "churn-model")
# the alias that marks the model in use
MODEL_ALIAS = os.environ.get("MODEL_ALIAS", "champion")
# the chance of leaving from which an offer is sent, chosen in lab 01
THRESHOLD = float(os.environ.get("CHURN_THRESHOLD", "0.19"))


@dataclass
class LoadedModel:
    """A model together with the facts about where it comes from."""

    # anything with a predict_proba method
    model: object
    # the name in the registry
    name: str
    # the version number
    version: str
    # the run that trained it
    run_id: str


def load_champion():
    """Ask the registry which version is the champion, then load that exact version."""
    # tell MLflow where the records are
    mlflow.set_tracking_uri(TRACKING_URI)
    # the version the alias points to right now
    version = mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    # load that version by number, so the model and the reported version always match
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{version.version}")
    # give back the model and its facts
    return LoadedModel(model=model, name=MODEL_NAME, version=str(version.version), run_id=version.run_id)
