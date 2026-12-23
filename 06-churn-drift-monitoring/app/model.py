"""Load the champion model from the folder model/, without MLflow.

WHERE THE MODEL COMES FROM
--------------------------
As in lab 05, the API doesn't open MLflow. export_model.py copies the champion out of this lab's
registry into the folder model/, and the API reads that folder once at start-up:

    registry  --(export_model.py)-->  model/  --(server starts)-->  model in memory

When retrain.py promotes a new champion, run export_model.py again and restart the API.
Every logged prediction names the model version, so the log shows when the switch happened.

HOW THE MODEL IS READ
---------------------
MLflow saved the pipeline with cloudpickle, a tool that turns a Python object into a file
(model.pkl) and back. Reading it back needs two things:

    1. the folder model/code on Python's search path, because the pipeline calls functions
       from churn.py (for example clean). sys.path is the list of folders where Python
       looks for modules when it meets an import.
    2. the same versions of pandas, scikit-learn and XGBoost that trained the model.
       pyproject.toml pins them with == for that reason.

Without MLflow the API needs fewer packages and starts faster.

THE SETTINGS (environment variables)
------------------------------------
    MODEL_DIR        where the model folder is: model/ in this lab
    CHURN_THRESHOLD  the chance of leaving from which we send an offer: 0.19 (from lab 01)

COMMON MISTAKES
---------------
- Different package versions here and in training: the model may fail to load,
  or worse, load and give slightly different numbers. Pin the versions.
- Forgetting to run export_model.py: the folder model/ is missing, and the API starts
  without a model (/health answers 503).
- Opening model.pkl from a source you don't trust: loading a pickle file can run any code.
  Only load models you made yourself.
"""

# json reads info.json
import json

# os reads settings from environment variables
import os

# sys holds Python's list of folders to search for modules
import sys

# dataclass makes a small class that only holds values
from dataclasses import dataclass

# Path builds folder and file paths
from pathlib import Path

# cloudpickle turns the saved file back into the pipeline object
import cloudpickle

# the model folder: next to the app folder, unless an environment variable says otherwise
MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parents[1] / "model"))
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


def load_model(model_dir=MODEL_DIR):
    """Read the pipeline and its facts from the model folder."""
    # the folder, as a Path even if a text was given
    model_dir = Path(model_dir)
    # the name, version and run written by export_model.py
    info = json.loads((model_dir / "info.json").read_text())
    # let Python find churn.py, which the pipeline needs
    code_dir = str(model_dir / "code")
    # add it only once, even if the model is loaded again
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    # open the pickle file in binary mode and rebuild the pipeline
    with open(model_dir / "model.pkl", "rb") as file:
        model = cloudpickle.load(file)
    # give back the model and its facts
    return LoadedModel(model=model, name=info["name"], version=info["version"], run_id=info["run_id"])
