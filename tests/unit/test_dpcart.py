import pytest
import pandas as pd
import numpy as np
import torch
from stg.DPCART.dpcart_synthesizer import DPCARTSynthesizer

def test_dpcart_initialization():
    """Test that DPCART can be initialized."""
    model = DPCARTSynthesizer()
    assert model.trained_data is None

def test_dpcart_fit_and_sample(sample_data):
    """Test DPCART training and sampling."""
    model = DPCARTSynthesizer(max_depth=5, epsilon_per_tree=1.0)
    
    model.fit(sample_data)
    
    samples = model.sample(10, return_dataframe=True)
    
    assert len(samples) == 10
    assert samples.shape[1] == sample_data.shape[1]

def test_dpcart_save_load(sample_data, tmp_path):
    """Test saving and loading."""
    model = DPCARTSynthesizer()
    model.fit(sample_data)
    
    import pickle
    save_path = tmp_path / "dpcart.pkl"
    with open(save_path, 'wb') as f:
        pickle.dump(model, f)
        
    with open(save_path, 'rb') as f:
        loaded_model = pickle.load(f)
        
    assert loaded_model.trained_data is not None


@pytest.mark.parametrize("name", ["epsilon", "epsilon_per_treee", "delta"])
def test_dpcart_refuses_a_setting_that_it_does_not_have(name):
    """An ignored privacy setting would run with the default budget and no error."""
    with pytest.raises(TypeError, match=f"{name}.*epsilon_per_tree"):
        DPCARTSynthesizer(**{name: 0.1})


def test_dpcart_accepts_a_config_file_and_shared_settings():
    config = {"model_type": "cpu", "epsilon_per_tree": 0.5, "description": "d", "speedup": "1x",
              "quality": "Medium", "epochs": 1, "batch_size": 32, "seed": 1}
    assert DPCARTSynthesizer(**config).epsilon_per_tree == 0.5


# --- Samples, not averages (#86) ---

def _table(rows=1000):
    """Whole-number labels with gaps, as main.py can give them, a text column, and y that follows the label."""
    rng = np.random.default_rng(0)
    label = rng.choice([0, 2, 5], rows, p=[0.5, 0.3, 0.2])
    return pd.DataFrame({"x": rng.normal(size=rows), "label": label, "text": rng.choice(["a", "b", "c"], rows),
                         "y": label * 10 + rng.normal(size=rows)})


DATA_INFO = {"transform_info": {"label": {"original_dtype": "categorical",
                                          "transformed_dtypes": {"label": "categorical"}}}}


def _fit(epsilon_per_tree=1.0, random_state=0, **kwargs):
    return _fit_table(_table(), epsilon_per_tree=epsilon_per_tree, random_state=random_state, **kwargs)


def _fit_table(table, **kwargs):
    model = DPCARTSynthesizer(DATA_INFO, **kwargs)
    model.fit(table)
    return model


@pytest.mark.parametrize("epsilon_per_tree", [1e-6, 1.0, 1e6])
def test_labels_in_data_info_stay_valid(epsilon_per_tree):
    model = _fit(epsilon_per_tree, max_depth=5)
    assert set(model.sample(500, return_dataframe=True)["label"]) == {0, 2, 5}
    assert set(model.generate(500)[:, 1].tolist()) == {0, 2, 5}


def test_pruned_trees_keep_the_distribution_of_each_column():
    """This small epsilon prunes about half of the root nodes. Each row then got one average."""
    real = _table()
    for seed in range(5):
        synthetic = _fit(1e-6, random_state=seed).sample(1000, return_dataframe=True)
        for col in ("x", "y"):
            assert synthetic[col].std() == pytest.approx(real[col].std(), rel=0.15), (seed, col)
        for col in ("label", "text"):
            shares = synthetic[col].value_counts(normalize=True) - real[col].value_counts(normalize=True)
            assert shares.abs().max() < 0.08, (seed, col)


def test_trees_with_no_pruning_keep_the_relation_between_columns():
    synthetic = _fit(1e6, max_depth=3).sample(1000, return_dataframe=True)
    assert synthetic["label"].astype(float).corr(synthetic["y"].astype(float)) > 0.95


def test_values_come_from_the_training_data():
    real = _table()
    synthetic = _fit().sample(500, return_dataframe=True)
    for col in real:
        assert set(synthetic[col]) <= set(real[col]), col


def test_seed_is_used_when_random_state_is_not_set():
    a, b, c = (_fit(random_state=None, seed=seed).sample(50, return_dataframe=True) for seed in (1, 1, 2))
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(c)


def test_a_second_fit_replaces_the_columns():
    model = _fit()
    model.fit(_table())
    assert sorted(model.numeric_cols + model.categorical_cols) == ["label", "text", "x", "y"]


def test_a_tensor_sample_does_not_change_the_next_dataframe_sample():
    """sample(n) replaced the list of text categories with the categories of its own rows."""
    model = _fit()
    before = model.sample(200, return_dataframe=True)
    model.sample(1)
    pd.testing.assert_frame_equal(before, model.sample(200, return_dataframe=True))


def test_the_index_does_not_show_which_real_row_was_used():
    assert _fit().sample(50, return_dataframe=True).index.tolist() == list(range(50))
