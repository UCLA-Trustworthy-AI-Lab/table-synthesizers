import pytest
import pandas as pd
import numpy as np
import torch
import shutil
import os
from stg.AutoDiff.autodiff_synthesizer import AutoDiffSynthesizer, AUTODIFF_AVAILABLE

pytestmark = pytest.mark.gpu

@pytest.mark.skipif(not AUTODIFF_AVAILABLE, reason="AutoDiff dependencies not installed")
def test_autodiff_initialization():
    """Test that AutoDiff can be initialized."""
    model = AutoDiffSynthesizer(n_epochs=1, diff_n_epochs=1)
    assert model.n_epochs == 1

@pytest.mark.skipif(not AUTODIFF_AVAILABLE, reason="AutoDiff dependencies not installed")
def test_autodiff_fit_and_sample(sample_data):
    """Test AutoDiff training and sampling."""
    model = AutoDiffSynthesizer(n_epochs=1, diff_n_epochs=1)
    
    # Fit model matches base class signature but overrides behavior
    model.fit(sample_data)
    
    # Sample
    samples = model.sample(10, return_dataframe=True)
    
    assert len(samples) == 10
    assert samples.shape[1] == sample_data.shape[1]

@pytest.mark.skipif(not AUTODIFF_AVAILABLE, reason="AutoDiff dependencies not installed")
def test_autodiff_save_load(sample_data, tmp_path):
    """Test saving and loading."""
    model = AutoDiffSynthesizer(n_epochs=1, diff_n_epochs=1)
    model.fit(sample_data)
    
    # AutoDiff has complex state (ds, score). 
    # Check if we can pickle the object for now as a basic persistence test.
    import pickle
    save_path = tmp_path / "autodiff.pkl"
    with open(save_path, 'wb') as f:
        pickle.dump(model, f)
        
    with open(save_path, 'rb') as f:
        loaded_model = pickle.load(f)
        
    assert loaded_model.ds is not None


# The length of the training (#89)

@pytest.mark.parametrize("config, expected", [
    ({"n_epochs": 7}, (7, 7)),
    ({"epochs": 7}, (7, 7)),
    ({"epochs": 7, "diff_n_epochs": 9}, (7, 9)),
    ({"n_epochs": 7, "diff_n_epochs": 9}, (7, 9)),
])
@pytest.mark.skipif(not AUTODIFF_AVAILABLE, reason="AutoDiff dependencies not installed")
def test_autodiff_epochs_set_both_phases(config, expected):
    model = AutoDiffSynthesizer(**config)
    assert (model.n_epochs, model.diff_n_epochs) == expected


# Repeated values of a numeric column (#89). The parser gives them a label in a helper column.

def _decode_exactly(table, n_rows, threshold=0.01):
    """Encode the table, and decode the same labels. The numbers get an offset, so only a label gives a real value."""
    from stg.AutoDiff.process_GQ import DataFrameParser, convert_to_table
    parser = DataFrameParser().fit(table, threshold)
    rows = torch.tensor(np.resize(parser.transform().astype("float32"), (n_rows, len(parser.column_name()))))
    bins, cats = parser.n_bins, parser.n_cats
    output = {"nums": rows[:, bins + cats:] + 0.3}
    if bins:
        output["bins"] = (rows[:, :bins] - 0.5) * 20
    if cats:
        output["cats"] = [torch.nn.functional.one_hot(rows[:, bins + i].long(), card) * 20.0
                          for i, card in enumerate(parser.cards)]
    return convert_to_table(table, output, threshold)


@pytest.mark.skipif(not AUTODIFF_AVAILABLE, reason="AutoDiff dependencies not installed")
@pytest.mark.parametrize("n_rows", [8, 400, 5000])
def test_repeated_values_keep_their_fraction(n_rows):
    values = [-0.9, -0.08, 0.0, 1.55]
    table = pd.DataFrame({"x": np.tile(values, 100)})
    decoded = _decode_exactly(table, n_rows)
    assert decoded["x"].tolist() == pytest.approx(np.resize(values, n_rows).tolist())


@pytest.mark.skipif(not AUTODIFF_AVAILABLE, reason="AutoDiff dependencies not installed")
@pytest.mark.parametrize("n_rows", [1000, 5000])
@pytest.mark.parametrize("repeated", [[1.5], [1.5, 2.5]], ids=["one value", "two values"])
def test_rare_repeated_values_do_not_become_labels(repeated, n_rows):
    table = pd.DataFrame({"x": np.r_[np.repeat(repeated, 20), np.linspace(5, 9, 960)]})
    table["y"] = np.linspace(0, 1, len(table))
    decoded = _decode_exactly(table, n_rows)
    first = 20 * len(repeated)
    assert decoded["x"][:first].tolist() == np.repeat(repeated, 20).tolist()
    assert (decoded["x"][first:len(table)] >= 5).all()
