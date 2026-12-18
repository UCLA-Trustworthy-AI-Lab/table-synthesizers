import pytest
import pandas as pd
import numpy as np
import torch

try:
    from stg.AIM.AIM import AIM, AIM_AVAILABLE
except ImportError:
    AIM_AVAILABLE = False


@pytest.mark.skipif(not AIM_AVAILABLE, reason="smartnoise-synth / private-pgm not installed")
def test_aim_initialization():
    """Test that AIM can be initialized with the real algorithm."""
    model = AIM(epsilon=0.5)
    assert model.epsilon == 0.5
    assert model.delta == 1e-9
    assert model.max_model_size == 80
    assert model.degree == 2


@pytest.mark.skipif(not AIM_AVAILABLE, reason="smartnoise-synth / private-pgm not installed")
def test_aim_fit_and_sample(sample_categorical_data):
    """Test AIM training and sampling with the real algorithm."""
    model = AIM(epsilon=1.0, epochs=1)

    model.fit(sample_categorical_data)

    samples = model.sample(10, return_dataframe=True)

    assert isinstance(samples, pd.DataFrame)
    assert len(samples) == 10
    assert samples.shape[1] == sample_categorical_data.shape[1]


@pytest.mark.skipif(not AIM_AVAILABLE, reason="smartnoise-synth / private-pgm not installed")
def test_aim_save_load(sample_categorical_data, tmp_path):
    """Test saving and loading the AIM model."""
    model = AIM(epsilon=1.0, epochs=1)
    model.fit(sample_categorical_data)

    save_path = tmp_path / "aim_checkpoint.pt"

    state = model.get_state()
    torch.save(state, save_path)

    new_model = AIM(epsilon=1.0)
    new_model.load_state(save_path)

    assert new_model.model_loaded is True
    samples = new_model.sample(5, return_dataframe=True)
    assert len(samples) == 5


@pytest.mark.skipif(not AIM_AVAILABLE, reason="smartnoise-synth / private-pgm not installed")
def test_aim_sample_tensor(sample_categorical_data):
    """Test that tensor output works."""
    model = AIM(epsilon=1.0, epochs=1)
    model.fit(sample_categorical_data)

    tensor_out = model.sample(8, return_dataframe=False)
    assert isinstance(tensor_out, torch.Tensor)
    assert tensor_out.shape[0] == 8
    assert tensor_out.shape[1] == sample_categorical_data.shape[1]


@pytest.mark.skipif(not AIM_AVAILABLE, reason="smartnoise-synth / private-pgm not installed")
def test_aim_custom_params(sample_categorical_data):
    """Test AIM with custom privacy parameters."""
    model = AIM(
        epsilon=3.0,
        delta=1e-5,
        max_model_size=40,
        degree=1,
        max_cells=5000,
    )
    model.fit(sample_categorical_data)
    samples = model.sample(10, return_dataframe=True)
    assert len(samples) == 10


@pytest.mark.skipif(not AIM_AVAILABLE, reason="smartnoise-synth / private-pgm not installed")
def test_aim_discrete_values(sample_categorical_data):
    """Test that AIM produces discrete values (it's a discrete mechanism)."""
    model = AIM(epsilon=1.0, epochs=1)
    model.fit(sample_categorical_data)
    samples = model.sample(20, return_dataframe=True)

    # Integer columns in training should produce integer-like values
    for col in ["col1", "col2"]:
        if col in samples.columns:
            vals = samples[col].dropna()
            if len(vals) > 0 and pd.api.types.is_numeric_dtype(vals):
                # Values should be within reasonable range of training data
                assert vals.min() >= sample_categorical_data[col].min() - 1
                assert vals.max() <= sample_categorical_data[col].max() + 1


@pytest.mark.skipif(not AIM_AVAILABLE, reason="smartnoise-synth / private-pgm not installed")
def test_aim_generate_before_fit():
    """Test that generating before fitting raises an error."""
    model = AIM(epsilon=1.0)
    with pytest.raises(RuntimeError, match="trained"):
        model.sample(5)


@pytest.mark.skipif(not AIM_AVAILABLE, reason="smartnoise-synth / private-pgm not installed")
def test_aim_large_sample(sample_categorical_data):
    """Test generating more samples than training data."""
    model = AIM(epsilon=1.0, epochs=1)
    model.fit(sample_categorical_data)
    samples = model.sample(200, return_dataframe=True)
    assert len(samples) == 200


@pytest.mark.skipif(not AIM_AVAILABLE, reason="smartnoise-synth / private-pgm not installed")
def test_aim_train_failure_stops_progress_timer(monkeypatch):
    """A failed fit must cancel the progress timer.

    start_threading() starts a non-daemon threading.Timer that reschedules
    itself. If train() raises before stop_threading(), the timer keeps the
    process alive after the work ends (pytest finishes but never exits).
    """
    import sys

    # `import stg.AIM.AIM` gives the AIM class (stg.AIM exports it), not the module.
    aim_module = sys.modules["stg.AIM.AIM"]

    class _FailingSynth:
        @staticmethod
        def create(*args, **kwargs):
            raise RuntimeError("backend failed")

    monkeypatch.setattr(aim_module, "SNSynthesizer", _FailingSynth)
    model = AIM(epsilon=1.0, epochs=1, checkpoint_interval_seconds=30)
    df = pd.DataFrame({"a": [0, 1, 2, 1], "b": [1, 0, 1, 0]})

    with pytest.raises(RuntimeError, match="backend failed"):
        model.train(df)

    timer = getattr(model, "timer", None)
    assert timer is not None, "start_threading() did not start a timer"
    timer.join(timeout=1)
    assert not timer.is_alive(), "progress timer still running after a failed fit"


# ------------------------------------------------------------------
# Continuous columns come back as values, not bin numbers (#84)
# ------------------------------------------------------------------
def _mixed_loader():
    """The main.py path: a DataLoader of a z-score column and a whole-number label column."""
    from torch.utils.data import DataLoader
    rng = np.random.default_rng(0)
    data = np.column_stack([rng.normal(0, 1, 300), rng.integers(0, 3, 300)]).astype(np.float32)
    return data, DataLoader(torch.tensor(data), batch_size=32)


def _assert_values_not_bins(out, data):
    zscore, label = out[:, 0], out[:, 1]
    assert zscore.min() >= data[:, 0].min() - 1e-3 and zscore.max() <= data[:, 0].max() + 1e-3
    assert not np.allclose(zscore, np.round(zscore)), "the z-score column is bin numbers"
    assert set(np.unique(label)) <= {0.0, 1.0, 2.0}


@pytest.mark.skipif(not AIM_AVAILABLE, reason="smartnoise-synth / private-pgm not installed")
def test_aim_gives_values_for_a_continuous_column():
    from stg.tableSynthesizer import TableSynthesizer
    data, loader = _mixed_loader()
    ts = TableSynthesizer("AIM", config={"epsilon": 10.0})
    ts.fit(loader)
    out = ts.sample(200).numpy()
    assert out.shape == (200, 2)
    _assert_values_not_bins(out, data)


@pytest.mark.skipif(not AIM_AVAILABLE, reason="smartnoise-synth / private-pgm not installed")
def test_aim_sample_also_gives_values():
    data, loader = _mixed_loader()
    model = AIM(epsilon=10.0)
    model.fit(loader)
    _assert_values_not_bins(model.sample(200).numpy(), data)


@pytest.mark.skipif(not AIM_AVAILABLE, reason="smartnoise-synth / private-pgm not installed")
def test_aim_keeps_the_bin_edges_in_its_state():
    data, loader = _mixed_loader()
    model = AIM(epsilon=10.0)
    model.fit(loader)
    loaded = AIM(epsilon=10.0)
    loaded.load_state(model.get_state())
    _assert_values_not_bins(loaded.generate(200).numpy(), data)
