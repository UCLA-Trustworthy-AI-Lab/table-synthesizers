import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from stg.TabDDPM.tab_ddpm import utils as tab_ddpm_utils
from stg.TabDDPM.tab_ddpm.modules import MLPDiffusion
from stg.TabDDPM.tabddpm import TabDDPM

pytestmark = pytest.mark.gpu


def test_tabddpm_initialization():
    model = TabDDPM(steps=1)
    assert model.steps == 1


def test_tabddpm_needs_no_torch_jit_script(monkeypatch):
    """torch 2.16 has no torch.jit.script, so the import failed and TabDDPM was not available."""
    monkeypatch.delattr(torch.jit, "script", raising=False)
    path = Path(tab_ddpm_utils.__file__)
    spec = importlib.util.spec_from_file_location("tab_ddpm_utils_without_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Two columns with 2 and 3 classes: each value becomes the logsumexp of its column.
    x = torch.log(torch.tensor([[1.0, 3.0, 1.0, 2.0, 5.0]]))
    got = module.sliced_logsumexp(x, torch.tensor([0, 2, 5]))
    torch.testing.assert_close(got.exp(), torch.tensor([[4.0, 4.0, 8.0, 8.0, 8.0]]))


def test_tabddpm_fit_and_sample(sample_data):
    model = TabDDPM(steps=1, num_timesteps=10)  # reduced steps for speed
    model.fit(sample_data)
    samples = model.sample(10, return_dataframe=True)
    assert len(samples) == 10
    assert samples.shape[1] == sample_data.shape[1]


# Each numeric column has its own range and each categorical column its own number of
# classes, so a value in the wrong column is always visible (#80).
NUMERIC = {"n0": (0, 1), "n10": (10, 11), "n20": (20, 21)}
CLASSES = {"c2": 2, "c3": 3, "c5": 5}


def _encoded_table(order, rows=300):
    """A table in the main.py format: one tensor column for each table column."""
    rng = np.random.default_rng(0)
    table, info = pd.DataFrame(), {}
    for i, col in enumerate(order):
        if col in NUMERIC:
            table[col] = rng.uniform(*NUMERIC[col], rows)
            dtype, dist = "continuous", []
        else:
            k = CLASSES[col]
            # The last class is the most frequent one, so that it is always in the output.
            table[col] = np.where(rng.random(rows) < 0.5, k - 1, rng.integers(0, k, rows)).astype(float)
            dtype = "categorical"
            dist = table[col].value_counts(normalize=True).sort_index().tolist()
        info[col] = {"original_dtype": dtype, "start_idx": i, "end_idx": i + 1,
                     "transformed_dtypes": {col: dtype}, "empirical_dist": dist}
    return table, {"transform_info": info, "encoded_width": len(order)}


def _fit(order, target=None, **config):
    table, info = _encoded_table(order)
    model = TabDDPM(info, target=target, **{"steps": 20, "num_timesteps": 20, **config})
    model.fit(DataLoader(torch.tensor(table.values, dtype=torch.float32), batch_size=32, shuffle=True))
    return model


@pytest.mark.parametrize("order, target", [
    (["c2", "n0", "c3", "n10", "c5", "n20"], None),
    (["c2", "n0", "c3", "n10", "n20", "c5"], "n10"),
    (["n0", "c2", "n10", "c3", "n20", "c5"], "c3"),
    (["n0", "c2", "n10", "c3", "n20", "c5"], None),
    (["n0", "n10", "n20"], None),
    (["n0", "n10", "n20"], "n0"),
    (["c2", "c3", "n20"], None),
    (["c2", "c3", "c5"], "c2"),
], ids=["numeric-last", "numeric-not-last", "categorical-not-last", "categorical-last",
        "all-numeric", "all-numeric-first", "one-numeric", "all-categorical"])
def test_each_value_is_in_its_own_column(order, target):
    samples = _fit(order, target).sample(200)
    assert samples.shape == (200, len(order))
    for i, col in enumerate(order):
        values = samples[:, i]
        if col in NUMERIC:
            low, high = NUMERIC[col]
            assert low <= values.min() and values.max() <= high, col
            assert values.unique().numel() > 1, f"{col} is constant"
        else:
            assert set(values.tolist()) == set(range(CLASSES[col])), col


def test_the_network_gets_small_numbers_for_the_categories(monkeypatch):
    """The network got log(1e-30) = -69 for each absent class, and could not learn the numbers (#80)."""
    largest = []
    forward = MLPDiffusion.forward

    def spy(self, x, timesteps, y=None):
        largest.append(x[:, 2:].abs().max().item())  # n0 and n10 are the first 2 inputs
        return forward(self, x, timesteps, y)

    monkeypatch.setattr(MLPDiffusion, "forward", spy)
    model = _fit(["n0", "c2", "n10", "c5", "c3"], steps=5, num_timesteps=5)
    assert len(largest) == 5 and max(largest) <= 1
    model.sample(10)
    assert len(largest) == 10 and max(largest) <= 1


def test_a_model_from_before_the_fix_must_be_trained_again():
    """Its weights expect the old network input, so its samples would be wrong (#80)."""
    state = _fit(["n0", "c2", "c3"]).get_state()
    del state["num_bounds"]
    model = TabDDPM()
    model.load_state(state)
    with pytest.raises(RuntimeError, match="[Tt]rain the model again"):
        model.sample(10)


def test_an_old_state_does_not_use_the_limits_of_an_earlier_training():
    """load_state() kept num_bounds of the first training, so the old weights gave wrong samples."""
    model = _fit(["n0", "c2", "c3"])
    state = model.get_state()
    del state["num_bounds"]
    model.load_state(state)
    with pytest.raises(RuntimeError, match="[Tt]rain the model again"):
        model.sample(10)


def test_a_loaded_state_gives_the_same_samples():
    model = _fit(["n0", "c2", "c3"])
    loaded = TabDDPM()
    loaded.load_state(model.get_state())
    assert torch.equal(loaded.sample(50), model.sample(50))


def _table_model():
    rng = np.random.default_rng(0)
    table = pd.DataFrame({"x": rng.normal(size=300), "c": rng.choice(["a", "b", "z"], 300),
                          "y": rng.choice(["u", "v"], 300)})
    model = TabDDPM(steps=2, num_timesteps=5)
    model.fit(table)
    return model


def test_the_state_has_no_rows_and_no_tools_of_the_process():
    """The state had the full encoded training table, a logger and the managers."""
    model = _table_model()
    state = model.get_state()
    assert model.encoded_data is not None and len(model.encoded_data) == 300
    tables = [k for k, v in state.items() if isinstance(v, (pd.DataFrame, pd.Series))
              or isinstance(v, (np.ndarray, torch.Tensor)) and 300 in v.shape]
    assert not tables
    assert not {"encoded_data", "_logger", "data_manager", "config_manager", "train_data", "device"} & set(state)


@pytest.mark.parametrize("as_file", [True, False])
def test_a_loaded_model_returns_the_same_table(tmp_path, as_file):
    model = _table_model()
    source = model.get_state()
    if as_file:
        source = tmp_path / "model.pt"
        torch.save(model.get_state(), source)
    loaded = TabDDPM()
    loaded.load_state(source)
    pd.testing.assert_frame_equal(loaded.sample(50, return_dataframe=True), model.sample(50, return_dataframe=True))


def test_an_old_file_loads_without_its_rows_and_gives_a_warning(caplog):
    model = _table_model()
    old = dict(model.__dict__)   # the state of the old version
    loaded = TabDDPM()
    manager = loaded.data_manager
    with caplog.at_level("WARNING"):
        loaded.load_state(old)
    assert "training table" in caplog.text
    assert loaded.encoded_data is None and loaded.data_manager is manager
    pd.testing.assert_frame_equal(loaded.sample(50, return_dataframe=True), model.sample(50, return_dataframe=True))


def test_a_load_does_not_keep_the_rows_of_an_earlier_training():
    model = _table_model()
    model.load_state(_table_model().get_state())
    assert model.encoded_data is None
