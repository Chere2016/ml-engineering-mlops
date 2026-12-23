"""Tests for load_model: reading a model folder the way the Docker image does."""

# json writes info.json
import json

# sys holds the list of folders where Python looks for modules
import sys

# Path builds file paths
from pathlib import Path

# cloudpickle saves a test model the same way MLflow saved the real one
import cloudpickle

# pandas makes the one-row table the pipeline expects
import pandas as pd

# pytest gives temporary folders and can skip a test
import pytest

from app.model import load_model

# the real model folder, filled by export_model.py
REAL_MODEL = Path(__file__).parents[1] / "model"


def make_model_folder(folder):
    """Build a tiny model folder whose model needs a function from code/, like the real one."""
    # the code folder, with a small module the model will need
    code = folder / "code"
    code.mkdir()
    (code / "tiny_rules.py").write_text("def chance(rows):\n    return [[0.75, 0.25]] * len(rows)\n")
    # import that module, as training would
    sys.path.insert(0, str(code))
    import tiny_rules

    # a model class that calls the module, saved with cloudpickle
    class TinyModel:
        def predict_proba(self, rows):
            return tiny_rules.chance(rows)

    (folder / "model.pkl").write_bytes(cloudpickle.dumps(TinyModel()))
    # the facts export_model.py would write
    (folder / "info.json").write_text(json.dumps({"name": "tiny", "version": "3", "run_id": "abc"}))
    # forget the module, so load_model has to find it again by itself
    sys.path.remove(str(code))
    del sys.modules["tiny_rules"]


def test_load_model_reads_the_folder(tmp_path):
    """The model, its facts and its helper code all come back from the folder."""
    # a fresh model folder in a temporary place
    make_model_folder(tmp_path)
    # load it like the API does at start-up
    loaded = load_model(tmp_path)
    # the facts from info.json
    assert (loaded.name, loaded.version, loaded.run_id) == ("tiny", "3", "abc")
    # the model works, which means code/tiny_rules.py was found
    assert loaded.model.predict_proba([1, 2]) == [[0.75, 0.25], [0.75, 0.25]]


def test_missing_folder_fails_clearly(tmp_path):
    """Without info.json, loading stops with a file error instead of a strange model."""
    # an empty folder has no model
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "nothing-here")


@pytest.mark.skipif(not (REAL_MODEL / "info.json").exists(), reason="run export_model.py first")
def test_real_model_predicts():
    """The exported model gives a chance between 0 and 1; version 1 is the lab 03 champion."""
    # the real model, as the API loads it
    loaded = load_model(REAL_MODEL)
    # the example customer as a one-row table
    customer = json.loads((Path(__file__).parents[1] / "examples" / "customer.json").read_text())
    # the chance of leaving
    probability = float(loaded.model.predict_proba(pd.DataFrame([customer]))[0, 1])
    assert 0 <= probability <= 1
    # version 1 is copied from lab 03, which answered 0.2834 for this customer
    if loaded.version == "1":
        assert round(probability, 4) == 0.2834
