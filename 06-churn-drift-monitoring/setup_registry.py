"""Start this lab's own MLflow registry with the current champion as version 1.

WHY A SEPARATE REGISTRY
-----------------------
The retraining step may promote a new champion. Doing that in the lab 03 registry would change
lab 03 and the model lab 05 exports. So this lab keeps its own registry (mlflow.db and
mlartifacts/ in this folder), and lab 03 is only read.

WHERE THE CHAMPION COMES FROM
-----------------------------
- If lab 03 is next to this folder, its champion is loaded and copied in.
- If not (for example on GitHub's computer), the champion is trained again with the same data,
  settings and seed. That gives exactly the same model: I checked that the chances of all
  1,409 test customers are identical.

Run it with:  uv run --group train python setup_registry.py
"""

# logging hides MLflow's info messages
import logging

# os reads settings from environment variables
import os

# MLflow keeps the runs and the registry
import mlflow

# the score used everywhere in this track
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

from churn import CHAMPION_SETTINGS, LAB, answers, customers, make_pipeline, split_three

# this lab's registry
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{LAB / 'mlflow.db'}")
# lab 03's registry, only read
LAB3_DB = LAB.parent / "03-experiment-tracking-mlflow" / "mlflow.db"
# the names used in the registry
EXPERIMENT, MODEL_NAME = "churn-monitoring", "churn-model"


def use_registry():
    """Point MLflow to this lab's registry and experiment, creating them the first time."""
    # show only real errors from MLflow
    logging.getLogger("mlflow").setLevel(logging.ERROR)
    mlflow.set_tracking_uri(TRACKING_URI)
    # the model files of this lab go into mlartifacts/ in this folder
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(LAB / "mlartifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT)


def log_pipeline(pipeline, sample):
    """Save a trained pipeline in the current run, with the code and versions it needs."""
    mlflow.sklearn.log_model(
        pipeline,
        name="model",
        serialization_format="cloudpickle",
        # churn.py goes with the model, because the pipeline calls its clean function
        code_paths=[str(LAB / "churn.py")],
        # the input columns and the output, worked out from a few rows
        signature=mlflow.models.infer_signature(sample, pipeline.predict_proba(sample)[:, 1]),
        pip_requirements=["pandas==3.1.2", "scikit-learn==1.10.0", "xgboost-cpu==3.4.1"],
    )


def load_champion_of_lab3():
    """The lab 03 champion, or None if lab 03 isn't next to this folder."""
    if not LAB3_DB.exists():
        return None
    # read lab 03's registry, then switch back to ours
    mlflow.set_tracking_uri(f"sqlite:///{LAB3_DB}")
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
    mlflow.set_tracking_uri(TRACKING_URI)
    return model


def main():
    """Register version 1 and give it the champion label, once."""
    use_registry()
    client = mlflow.MlflowClient()
    # do nothing if this registry already has a champion
    try:
        version = client.get_model_version_by_alias(MODEL_NAME, "champion")
        print(f"the registry already has a champion: version {version.version}")
        return
    except mlflow.exceptions.MlflowException:
        pass
    # the same three parts as in labs 01 to 03
    train, new, _ = split_three()
    # copy lab 03's champion, or train it again in exactly the same way
    champion = load_champion_of_lab3()
    source = "copied from lab 03"
    if champion is None:
        champion = make_pipeline(XGBClassifier(**CHAMPION_SETTINGS)).fit(customers(train), answers(train))
        source = "trained again with the lab 03 settings"
    # one run that holds the champion and its score on the new customers (week 1)
    with mlflow.start_run(run_name="champion from lab 03") as run:
        mlflow.log_params(CHAMPION_SETTINGS)
        mlflow.set_tags({"source": source, "trained_on": "reference"})
        chance = champion.predict_proba(customers(new))[:, 1]
        mlflow.log_metric("week1_pr_auc", average_precision_score(answers(new), chance))
        log_pipeline(champion, customers(train).head(5))
    # version 1 of the model, with the champion label
    number = mlflow.register_model(f"runs:/{run.info.run_id}/model", MODEL_NAME).version
    client.set_registered_model_alias(MODEL_NAME, "champion", number)
    print(f"registered {MODEL_NAME} version {number} as champion ({source})")


# run main() only when the file is started as a script
if __name__ == "__main__":
    main()
