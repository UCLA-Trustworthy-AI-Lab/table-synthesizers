"""TabSyn and TabDiff train in a folder of their own, and not in the installed package."""
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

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
def test_a_model_loads_the_state_of_a_trained_model(name):
    trained, loaded = (TableSynthesizer(name, {"epochs": 2, "seed": 0}).model for _ in range(2))
    try:
        trained.train(_table(0))
        expected = trained.sample(20, return_dataframe=True)
        loaded.load_state(trained.get_state())
        pd.testing.assert_frame_equal(loaded.sample(20, return_dataframe=True), expected)
        loaded.cleanup()   # must not delete the folder of the trained model
        pd.testing.assert_frame_equal(trained.sample(20, return_dataframe=True), expected)
        # Its own state: the folder stays its own, so cleanup() must delete it.
        folder = trained._run_dir
        trained.load_state(trained.get_state())
        trained.cleanup()
        assert not os.path.exists(folder)
    finally:
        trained.cleanup()
        loaded.cleanup()
