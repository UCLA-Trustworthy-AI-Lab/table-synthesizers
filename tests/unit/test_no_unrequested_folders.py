"""The library makes a folder only when it writes a file into it (#60)."""
import os

import numpy as np
import pandas as pd
import pytest

from stg.config_manager import ConfigManager
from stg.data_manager import DataManager
from stg.tableSynthesizer import TableSynthesizer


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _table():
    rng = np.random.default_rng(0)
    return pd.DataFrame({"x": rng.normal(size=60), "c": rng.choice(["a", "b"], 60)})


def test_a_model_run_leaves_the_current_folder_empty(folder):
    synthesizer = TableSynthesizer("Identity", config={"epochs": 1})
    synthesizer.fit(_table())
    synthesizer.sample(5)
    assert os.listdir(folder) == []


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root can write everywhere")
def test_a_model_runs_in_a_read_only_folder(folder):
    folder.chmod(0o555)
    try:
        synthesizer = TableSynthesizer("Identity", config={"epochs": 1})
        synthesizer.fit(_table())
        assert len(synthesizer.sample(5)) > 0
    finally:
        folder.chmod(0o755)


def test_the_data_manager_reads_nothing_from_a_missing_folder(folder):
    manager = DataManager("M")
    assert manager.list_checkpoints() == manager.list_samples() == manager.list_preprocessed_datasets() == []
    assert manager.load_checkpoint() is manager.load_samples() is manager.load_preprocessed_data("d") is None
    manager.cleanup_checkpoints()
    manager.cleanup_temp_files()
    assert manager.get_storage_info()["storage"]["samples"]["count"] == 0
    assert os.listdir(folder) == []


@pytest.mark.parametrize("save,name", [
    (lambda m: m.save_checkpoint({"a": 1}), "checkpoints"),
    (lambda m: m.save_samples(_table(), metadata={"a": 1}), "samples"),
    (lambda m: m.save_preprocessed_data({"a": 1}, "d"), "preprocessed"),
    (lambda m: m.get_temp_dir(), "temp"),
], ids=["checkpoint", "samples", "preprocessed", "temp"])
def test_a_save_makes_only_its_own_folder(folder, save, name):
    assert save(DataManager("M")).exists()
    assert os.listdir(folder / "data" / "M") == [name]


def test_the_config_manager_makes_its_folder_when_it_saves(folder):
    manager = ConfigManager()
    manager.load_config("M")
    assert os.listdir(folder) == []
    manager.save_config("M", {"epochs": 1})
    assert ConfigManager().load_config("M")["epochs"] == 1
    assert os.listdir(folder) == ["config"]
