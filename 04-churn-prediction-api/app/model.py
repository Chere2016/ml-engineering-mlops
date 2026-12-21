"""Find the champion model in the MLflow registry and load it."""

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
