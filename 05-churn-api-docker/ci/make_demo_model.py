"""Write a stand-in model into model/, so CI can build and start the real image.

WHY
---
The real model is never stored in git, so GitHub's machine doesn't have it. But we still want
CI to prove that the runtime image builds, starts, loads a model folder and answers requests.
So CI writes a small model in the same format first:

    model/
    ├── model.pkl    a scikit-learn DummyClassifier saved with cloudpickle
    ├── code/        empty: this model needs no helper code
    └── info.json    name "demo-model", version "0"

The DummyClassifier ignores the customer and always gives the share of leavers it was shown.
Its answers mean nothing; it only checks the plumbing. Never deploy an image built with it.

Run it with:  uv run --no-dev python ci/make_demo_model.py
"""

# json writes info.json
import json

# Path builds folder and file paths
from pathlib import Path

# cloudpickle saves the model the same way MLflow saved the real one
import cloudpickle

# a model that ignores its input
from sklearn.dummy import DummyClassifier

# the model folder of this lab
MODEL_DIR = Path(__file__).resolve().parents[1] / "model"


def main():
    """Fit the dummy model on tiny made-up data and save it as a model folder."""
    # one made-up input column; 1 of 4 rows is a leaver, so it will always say 25%
    model = DummyClassifier(strategy="prior").fit([[0], [0], [0], [0]], [0, 0, 0, 1])
    # the folder and its empty code folder
    (MODEL_DIR / "code").mkdir(parents=True, exist_ok=True)
    # the model file
    (MODEL_DIR / "model.pkl").write_bytes(cloudpickle.dumps(model))
    # the facts the API reports
    info = {"name": "demo-model", "version": "0", "run_id": "none"}
    (MODEL_DIR / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    # say where it went
    print(f"wrote a demo model to {MODEL_DIR}")


# run main() only when the file is started as a script
if __name__ == "__main__":
    main()
