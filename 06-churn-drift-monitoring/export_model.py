"""Copy the champion model out of this lab's MLflow registry into the folder model/, for the API.

WHAT THIS SCRIPT DOES
---------------------
The API reads its model from the folder model/, as in lab 05. This script fills that folder:

    this lab's registry  --("which version is champion?")-->  copy that version  -->  model/

After this, model/ holds everything the API needs:

    model/
    ├── model.pkl     the trained pipeline (cleaning + preparation + XGBoost)
    ├── code/         churn.py, the functions the pipeline uses (for example clean)
    ├── MLmodel       MLflow's description of the model
    └── info.json     name, version and run, written by this script

Run it with:

    uv run --group train python export_model.py

Run it again after a new champion is promoted, then restart the API to serve the new model.
"""

# json writes the small info file
import json

# logging hides MLflow's info messages
import logging

# os reads settings from environment variables
import os

# shutil deletes an old copy of the folder
import shutil

# Path builds folder and file paths
from pathlib import Path

# MLflow reads the registry and downloads the model files
import mlflow

# show only real errors from MLflow
logging.getLogger("mlflow").setLevel(logging.ERROR)

# this lab's folder
HERE = Path(__file__).resolve().parent
# this lab's own registry (see setup_registry.py), can be changed with an environment variable
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{HERE / 'mlflow.db'}")
# the model name and the label that marks the version in use
MODEL_NAME = os.environ.get("MODEL_NAME", "churn-model")
MODEL_ALIAS = os.environ.get("MODEL_ALIAS", "champion")
# where the copy goes
MODEL_DIR = HERE / "model"


def main():
    """Find the champion version, copy its files and write info.json."""
    # tell MLflow where the records are
    mlflow.set_tracking_uri(TRACKING_URI)
    # ask the registry which version has the champion label
    version = mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    # start from an empty folder, so no file from an older model stays behind
    shutil.rmtree(MODEL_DIR, ignore_errors=True)
    # download that exact version into model/
    mlflow.artifacts.download_artifacts(
        artifact_uri=f"models:/{MODEL_NAME}/{version.version}", dst_path=str(MODEL_DIR)
    )
    # remove Python's cache folders, they are not part of the model
    for cache in MODEL_DIR.rglob("__pycache__"):
        shutil.rmtree(cache)
    # the facts the API reports in every answer
    info = {"name": MODEL_NAME, "version": str(version.version), "run_id": version.run_id}
    # save them next to the model
    (MODEL_DIR / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    # say what was copied
    print(f"copied {MODEL_NAME} version {version.version} (run {version.run_id}) to {MODEL_DIR}")


# run main() only when the file is started as a script
if __name__ == "__main__":
    main()
