import pytest
import pandas as pd
import numpy as np
import torch
from stg.CART.cart_synthesizer import CARTSynthesizer

def test_cart_initialization():
    """Test that CART can be initialized."""
    model = CARTSynthesizer()
    assert model.trained_data is None

def test_cart_fit_and_sample(sample_data):
    """Test CART training and sampling."""
    model = CARTSynthesizer(max_depth=5)
    
    model.fit(sample_data)
    
    samples = model.sample(10, return_dataframe=True)
    
    assert len(samples) == 10
    assert samples.shape[1] == sample_data.shape[1]

def test_cart_save_load(sample_data, tmp_path):
    """Test saving and loading."""
    model = CARTSynthesizer()
    model.fit(sample_data)
    
    import pickle
    save_path = tmp_path / "cart.pkl"
    with open(save_path, 'wb') as f:
        pickle.dump(model, f)
        
    with open(save_path, 'rb') as f:
        loaded_model = pickle.load(f)
        
    assert loaded_model.trained_data is not None


# --- Copied rows ---

def _table(rows=900):
    rng = np.random.default_rng(0)
    return pd.DataFrame({"a": rng.normal(size=rows), "b": rng.normal(size=rows),
                         "text": rng.choice(["u", "v", "w"], rows), "c": rng.normal(size=rows)})


def _copy_rate(model, table):
    rows = set(table.itertuples(index=False, name=None))
    samples = model.sample(1000, return_dataframe=True)
    return np.mean([row in rows for row in samples.itertuples(index=False, name=None)])


def _copy_warnings(caplog):
    return [r.levelname for r in caplog.records if "copies of real training rows" in r.message]


@pytest.mark.parametrize("config", [{}, {"max_depth": 20}])
def test_cart_samples_are_not_copies_of_the_training_rows(config, caplog):
    table = _table()
    model = CARTSynthesizer(random_state=0, **config)
    model.fit(table)
    assert _copy_rate(model, table) < 0.02
    assert _copy_warnings(caplog) == []


def test_cart_uses_min_samples_leaf_and_warns_if_it_is_small(caplog):
    table = _table()
    model = CARTSynthesizer(random_state=0, min_samples_leaf=1)
    model.fit(table)
    assert _copy_rate(model, table) == 1.0
    assert _copy_warnings(caplog) == ["WARNING"]


def test_cart_warns_that_a_table_of_one_column_gives_copies(caplog):
    CARTSynthesizer().fit(_table()[["a"]])
    assert _copy_warnings(caplog) == ["WARNING"]


def test_cart_tensor_sample_uses_the_labels_of_the_training():
    """A sample without the first label must not change the codes, or the labels of later samples."""
    table = pd.DataFrame({"x": np.arange(300.0), "text": ["a"] + ["b"] * 150 + ["c"] * 149})
    model = CARTSynthesizer(random_state=0)
    model.fit(table)
    before = model.sample(20, return_dataframe=True)
    assert set(before["text"]) == {"b", "c"}
    codes = model.sample(20)[:, 1].tolist()
    assert codes == before["text"].map({"a": 0, "b": 1, "c": 2}).tolist()
    pd.testing.assert_frame_equal(model.sample(20, return_dataframe=True), before)


@pytest.mark.parametrize("value", [0, -1, 0.5, "10", None, True])
def test_cart_refuses_a_min_samples_leaf_that_is_not_a_whole_number(value):
    with pytest.raises(ValueError, match="min_samples_leaf"):
        CARTSynthesizer(min_samples_leaf=value)


def test_cart_model_of_an_earlier_version_gives_no_copies():
    """The trees are made in sample(), so an old pickle must also get the minimum."""
    table = _table()
    model = CARTSynthesizer(random_state=0)
    model.fit(table)
    model.__dict__.pop("min_samples_leaf", None)
    assert _copy_rate(model, table) < 0.02
