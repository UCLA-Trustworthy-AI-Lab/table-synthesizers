"""TabSyn and TabDiff train in a folder of their own, and not in the installed package."""
import os
import pickle
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import stg
from stg.tableSynthesizer import DEFAULT_MODELS, TableSynthesizer

PACKAGE = Path(stg.__file__).resolve().parent


@pytest.fixture(params=["TabSyn", "TabDiff"])
def name(request):
    if request.param not in DEFAULT_MODELS:
        pytest.skip(f"{request.param} is not installed")
    return request.param


def _table(offset):
    rng = np.random.default_rng(0)
    return pd.DataFrame({"x": rng.normal(offset, 1, 200), "c": rng.choice(["a", "b"], 200),
                         "y": rng.normal(offset, 1, 200)})


def _run_folders(tmp_path):
    """The folders of the models. torch can also put a cache there (torchinductor_<user>)."""
    return [p.name for p in tmp_path.iterdir() if p.name.startswith("stg_")]


def _files(folder):
    return {p for p in folder.rglob("*") if "__pycache__" not in p.parts}


def test_two_models_with_the_same_dataset_name_do_not_share_files(name, tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr("tempfile.tempdir", None)
    package, folder = _files(PACKAGE / name), os.getcwd()
    first, second = (TableSynthesizer(name, {"epochs": 2, "seed": 0, "dataset_name": "same"}).model for _ in range(2))
    try:
        first.train(_table(0))
        before = first.sample(20, return_dataframe=True)
        second.train(_table(1000))
        assert _files(PACKAGE / name) == package, "training wrote into the package"
        pd.testing.assert_frame_equal(first.sample(20, return_dataframe=True), before)
        assert second.sample(20, return_dataframe=True)["x"].mean() > 500
        assert len(_run_folders(tmp_path)) == 2
        second.cleanup()
        assert len(_run_folders(tmp_path)) == 1
        pd.testing.assert_frame_equal(first.sample(20, return_dataframe=True), before)
    finally:
        first.cleanup()
        second.cleanup()
    assert _run_folders(tmp_path) == [], "cleanup left files"
    assert os.getcwd() == folder


def test_the_folder_goes_when_the_training_fails(name, tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr("tempfile.tempdir", None)
    monkeypatch.setattr("sys.executable", shutil.which("false"))
    with pytest.raises(RuntimeError, match="training failed"):
        TableSynthesizer(name, {"epochs": 2}).model.train(_table(0))
    assert _run_folders(tmp_path) == []


@pytest.mark.parametrize("name", ["TabDiff"], indirect=True)   # TabSyn has no state
def test_a_saved_model_does_not_hold_the_training_rows(name):
    synthesizer, table = TableSynthesizer(name, {"epochs": 2, "seed": 0}), _table(0)
    try:
        synthesizer.model.train(table)
        state = synthesizer.get_checkpoint()
    finally:
        synthesizer.model.cleanup()
    assert not [key for key, value in state.items() if isinstance(value, pd.DataFrame)]
    # The rows in each form that the training files have: CSV text, float64 and float32.
    # The weights have millions of float32 numbers, so some are equal to a value by chance.
    whole = pickle.dumps(state)
    small = pickle.dumps({**state, "files": {k: v for k, v in state["files"].items() if not k.endswith(".pt")}})
    for column in ("x", "y"):
        found = sum(repr(float(v)).encode() in whole or np.float64(v).tobytes() in whole
                    or np.float32(v).tobytes() in small or np.float64(np.float32(v)).tobytes() in small
                    for v in table[column])
        # 10 quantiles convert the values back. Some of them are real values, such as the minimum.
        assert found <= 10, f"{found} of the {len(table)} values of {column} are in the state"


@pytest.mark.parametrize("name", ["TabDiff"], indirect=True)
def test_a_saved_model_does_not_need_the_folder_of_the_training(name, tmp_path, caplog):
    trained, loaded = (TableSynthesizer(name, {"epochs": 2, "seed": 0}) for _ in range(2))
    try:
        trained.model.train(_table(0))
        expected = trained.model.sample(20, return_dataframe=True)
        torch.save(trained.get_checkpoint(), tmp_path / "model.pt")
        assert "contains the full training table" not in caplog.text

        # Its own state: the old folder goes, and the model can sample.
        old_folder = trained.model._run_dir
        trained.load_checkpoint(trained.get_checkpoint())
        assert not os.path.exists(old_folder)
        pd.testing.assert_frame_equal(trained.model.sample(20, return_dataframe=True), expected)

        trained.model.cleanup()   # as when the Python process of the training stops
        with pytest.raises(RuntimeError, match="no trained weights"):
            trained.get_checkpoint()
        loaded.load_checkpoint(tmp_path / "model.pt")
        pd.testing.assert_frame_equal(loaded.model.sample(20, return_dataframe=True), expected)
        assert len(loaded.model.sample()) == 200   # by default, as many rows as the training table
        # A loaded model can be saved again.
        trained.load_checkpoint(loaded.get_checkpoint())
        pd.testing.assert_frame_equal(trained.model.sample(20, return_dataframe=True), expected)
    finally:
        trained.model.cleanup()
        loaded.model.cleanup()
