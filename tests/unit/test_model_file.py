"""A model file must not run code when it is opened (#60)."""
import builtins
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from stg import model_file, service
from stg.service import _without_training_rows
from stg.tableSynthesizer import TableSynthesizer

COLUMNS = {"x": ("x_zscore", "continuous"), "c": ("c_classLabels", "categorical")}


def _model(name):
    if name == "PATECTGAN":
        return TableSynthesizer(name, {"epsilon": 3.0})
    info = {c: {"original_dtype": kind, "start_idx": i, "end_idx": i + 1, "transformed_dtypes": {column: kind},
                "empirical_dist": [0.5, 0.5] if kind == "categorical" else []}
            for i, (c, (column, kind)) in enumerate(COLUMNS.items())}
    return TableSynthesizer(name, {"epochs": 1, "batch_size": 100}, {"transform_info": info, "encoded_width": 2})


def _mixed_table():
    rng = np.random.default_rng(0)
    table = pd.DataFrame({"f": rng.normal(size=300), "i": rng.integers(0, 50, 300), "s": rng.choice(["a", "b"], 300),
                          "b": rng.integers(0, 2, 300).astype(bool), "n": rng.integers(0, 3, 300).astype(float),
                          "o": rng.choice(["u", "v"], 300)})
    table["o"] = table["o"].astype("category")
    table["s2"] = table["s"].astype("string")
    table["i2"] = table["i"].astype("Int64")
    table.loc[:20, ["s", "s2"]] = None
    return table


@pytest.fixture(scope="module", params=["CTGAN", "TVAE", "PATECTGAN"])
def trained(request):
    model = _model(request.param)
    if request.param == "PATECTGAN":
        model.fit(_mixed_table())
    else:
        rng = np.random.default_rng(0)
        rows = np.column_stack([rng.normal(size=300), np.arange(300) % 2]).astype("float32")
        model.fit(DataLoader(torch.tensor(rows), batch_size=32))
    return request.param, model


def _sample(model):
    torch.manual_seed(3)
    np.random.seed(3)
    out = model.sample(50)
    return out if isinstance(out, pd.DataFrame) else pd.DataFrame(out.detach().cpu().numpy())


class _Attack:
    """pickle calls the function when it opens the file."""

    def __init__(self, path):
        self.path = str(path)

    def __reduce__(self):
        return builtins.open, (self.path, "w")


def test_a_file_that_runs_code_is_refused(trained, tmp_path):
    name, model = trained
    marker = tmp_path / "marker"
    torch.save({**model.get_checkpoint(), "extra": _Attack(marker)}, tmp_path / "model.pt")
    with pytest.raises(ValueError, match="not opened"):
        _model(name).load_checkpoint(tmp_path / "model.pt")
    assert not marker.exists()


@pytest.mark.parametrize("as_text", [True, False])
def test_a_saved_model_loads_and_gives_the_same_samples(trained, tmp_path, as_text):
    name, model = trained
    path = tmp_path / "model.pt"
    torch.save(model.get_checkpoint(), path)
    new = _model(name)
    new.load_checkpoint(str(path) if as_text else path)
    pd.testing.assert_frame_equal(_sample(new), _sample(model))


def test_the_file_of_the_service_loads(trained, tmp_path):
    name, model = trained
    torch.save(_without_training_rows(model.get_checkpoint()), tmp_path / "model.pt")
    new = _model(name)
    new.load_checkpoint(tmp_path / "model.pt")
    assert len(_sample(new)) == 50


def test_a_state_in_memory_loads(trained):
    """load_checkpoint_from_manager() gives a dict."""
    name, model = trained
    new = _model(name)
    new.load_checkpoint(model.get_checkpoint())
    pd.testing.assert_frame_equal(_sample(new), _sample(model))


def test_the_manager_refuses_a_file_that_runs_code(trained, tmp_path):
    from stg.data_manager import DataManager

    name, model = trained
    new, marker = _model(name).model, tmp_path / "marker"
    new.data_manager = DataManager(name, base_data_dir=str(tmp_path))
    new.data_manager.save_checkpoint(model.get_checkpoint(), "good", metadata={"epoch": 1})
    new.data_manager.save_checkpoint({"extra": _Attack(marker)}, "bad")
    assert new.load_checkpoint_from_manager("good")
    with pytest.raises(ValueError, match="not opened"):
        new.load_checkpoint_from_manager("bad")
    assert not marker.exists()


def test_a_trusted_file_opens_with_a_warning(tmp_path, monkeypatch, caplog):
    path = tmp_path / "model.pt"
    torch.save({"value": _Attack(tmp_path / "marker")}, path)
    monkeypatch.setenv("STG_TRUST_MODEL_FILES", "1")
    with caplog.at_level("WARNING", "stg.model_file"):
        model_file.load(path, list)["value"].close()
    assert (tmp_path / "marker").exists() and "can run code" in caplog.text


def test_a_model_with_no_list_opens_with_a_warning(tmp_path, caplog):
    torch.save({"value": pd.Timestamp(0)}, tmp_path / "model.pt")
    with caplog.at_level("WARNING", "stg.model_file"):
        assert model_file.load(tmp_path / "model.pt")["value"] == pd.Timestamp(0)
    assert "can run code" in caplog.text


def test_the_service_refuses_it_also_with_the_correct_digest(tmp_path):
    """The digest is in the same folder as the model, so an attacker can change both."""
    folder, marker = tmp_path / "model", tmp_path / "marker"
    folder.mkdir()
    torch.save({"data_sampler": _Attack(marker)}, folder / "model.pt")
    good = _model("CTGAN").model.data_info
    meta = {"model": "CTGAN", "config": {}, "data_info": good, "columns": ["x_zscore", "c_classLabels"],
            "model_sha256": hashlib.sha256((folder / "model.pt").read_bytes()).hexdigest(), "run_id": "r", "inputs": {},
            "started_at": "", "finished_at": "", "rows": 1, "extra": {}, "reference": {}}
    (folder / "run_meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="not opened"):
        service.sample({"STG_SAMPLES": "5", "STG_MODEL_DIR": str(folder), "STG_OUTPUT_DIR": str(tmp_path / "out")})
    assert not marker.exists()
