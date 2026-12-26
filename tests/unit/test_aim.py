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
    # Not the exact limits of the data: the model must not show them (#134).
    assert np.abs(zscore).max() <= 8 and zscore.std() > 0.5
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


# ------------------------------------------------------------------
# Each use of TableSynthesizer.sample() works with each type (#123)
# ------------------------------------------------------------------
def _typed_table(rows=600):
    rng = np.random.default_rng(0)
    city = rng.choice(["NY", "LA", "SF"], rows, p=[0.6, 0.3, 0.1])
    return pd.DataFrame({
        "x": rng.normal(size=rows), "city": city, "kind": pd.Categorical(city), "flag": rng.random(rows) < 0.3,
        "count": rng.integers(3, 6, rows), "big": rng.choice([2**40 + 1, 2**40 + 3], rows),
    })


def _fit_table(table):
    from stg.tableSynthesizer import TableSynthesizer
    ts = TableSynthesizer("AIM", config={"epsilon": 10.0, "delta": 1e-6, "preprocessor_eps": 1.0, "rounds": 12})
    ts.fit(table)
    return ts


@pytest.fixture(scope="module")
def typed_model():
    if not AIM_AVAILABLE:
        pytest.skip("smartnoise-synth / private-pgm not installed")
    return _fit_table(_typed_table())


def _check_types(out, table):
    assert list(out.columns) == list(table.columns)
    assert out.dtypes.to_dict() == table.dtypes.to_dict()
    for col in ("city", "kind", "count", "big"):  # float32 cannot hold the values of "big"
        assert set(out[col]) <= set(table[col]), col


def test_aim_dataframe_output_has_the_types_of_the_input(typed_model):
    out = typed_model.sample(200, return_dataframe=True)
    assert len(out) == 200
    _check_types(out, _typed_table())
    assert (out["city"] == "NY").mean() == pytest.approx(0.6, abs=0.2)


def test_aim_tensor_output_gives_the_position_of_a_text_category(typed_model):
    """The positions must not depend on which categories are in the sample."""
    out = typed_model.sample(200)
    assert out.shape == (200, 6)
    assert set(out[:, 1].tolist()) <= {0.0, 1.0, 2.0}
    assert (out[:, 1] == 1).float().mean().item() == pytest.approx(0.6, abs=0.2)  # LA, NY, SF
    single = {typed_model.model.sample(1)[0, 1].item() for _ in range(30)}
    assert 1.0 in single and len(single) > 1


def test_aim_decodes_a_tensor_that_is_not_the_last_sample(typed_model):
    first = typed_model.sample(50)
    typed_model.sample(50)
    out = typed_model.model.decode_samples(first)
    assert out["city"].tolist() == [["LA", "NY", "SF"][int(i)] for i in first[:, 1]]
    assert out["count"].tolist() == first[:, 4].int().tolist()


@pytest.mark.skipif(not AIM_AVAILABLE, reason="smartnoise-synth / private-pgm not installed")
def test_aim_missing_values_stay_missing():
    """A missing number was 0 in the tensor output."""
    rng = np.random.default_rng(0)
    table = pd.DataFrame({"city": rng.choice(["NY", "LA"], 600).astype(object), "k": rng.integers(3, 6, 600) * 1.0})
    table.loc[::4, "city"] = None
    table.loc[1::4, "k"] = np.nan
    ts = _fit_table(table)
    out = ts.sample(400, return_dataframe=True)
    assert out.isna().mean().tolist() == pytest.approx([0.25, 0.25], abs=0.1)
    tensor = ts.sample(400)
    assert tensor.isnan().float().mean(dim=0).tolist() == pytest.approx([0.25, 0.25], abs=0.1)
    assert set(tensor[:, 1][~tensor[:, 1].isnan()].tolist()) <= {3.0, 4.0, 5.0}


def test_aim_a_loaded_model_keeps_the_types(typed_model, tmp_path):
    from stg.tableSynthesizer import TableSynthesizer
    torch.save(typed_model.get_checkpoint(), tmp_path / "aim.pt")
    loaded = TableSynthesizer("AIM", config={"epsilon": 10.0, "preprocessor_eps": 1.0, "rounds": 12})
    loaded.load_checkpoint(tmp_path / "aim.pt")
    _check_types(loaded.sample(50, return_dataframe=True), _typed_table())


@pytest.mark.skipif(not AIM_AVAILABLE, reason="smartnoise-synth / private-pgm not installed")
def test_aim_dataframe_output_after_a_dataloader():
    data, loader = _mixed_loader()
    ts = _fit_table(loader)
    out = ts.sample(200, return_dataframe=True)
    assert list(out.columns) == ["col_0", "col_1"]
    _assert_values_not_bins(out.to_numpy(), data)


# ------------------------------------------------------------------
# Privacy: the model keeps no training data (#134)
# ------------------------------------------------------------------
needs_aim = pytest.mark.skipif(not AIM_AVAILABLE, reason="smartnoise-synth / private-pgm not installed")


def _private_table(rows=600):
    rng = np.random.default_rng(1)
    return pd.DataFrame({"x": rng.normal(size=rows), "city": rng.choice(["NY", "LA"], rows),
                         "count": rng.integers(3, 6, rows)})


def _info(name="x_raw"):
    return {"transform_info": {
        "x": {"original_dtype": "continuous", "transformed_dtypes": {name: "continuous"},
              "start_idx": 0, "end_idx": 1, "empirical_dist": []},
        "k": {"original_dtype": "categorical", "transformed_dtypes": {"k_label": "categorical"},
              "start_idx": 1, "end_idx": 2, "empirical_dist": [0.123456789, 0.876543211]}}}


def _saved(model):
    """The bytes of the state and of the complete object."""
    import pickle
    whole = {k: v for k, v in vars(model).items() if k not in ("timer", "prng", "_logger")}  # not data, and pickle refuses them
    return pickle.dumps(model.get_state()) + pickle.dumps(whole)


def _sizes(item, seen=None):
    """The length of each container in the model."""
    seen = set() if seen is None else seen
    if id(item) in seen or isinstance(item, (str, bytes, type)):
        return
    seen.add(id(item))
    if hasattr(item, "shape") or isinstance(item, (list, tuple, dict, set, pd.Index)):
        yield from getattr(item, "shape", None) or [len(item)] if hasattr(item, "__len__") else []
    if isinstance(item, dict):
        children = item.values()
    elif isinstance(item, (list, tuple, set)):
        children = item
    else:
        children = getattr(item, "__dict__", {}).values()
    for child in children:
        yield from _sizes(child, seen)


def _is_in(value, saved):
    return any(np.array([value], kind).tobytes() in saved for kind in ("<f8", ">f8", "<f4"))


@needs_aim
def test_aim_keeps_no_rows_of_a_dataframe():
    table = _private_table()
    model = AIM(epsilon=3.0, delta=1e-6, preprocessor_eps=0.5)
    model.fit(table)
    saved = _saved(model)
    assert sum(_is_in(v, saved) for v in table["x"]) < 4  # a few by chance
    assert not any(isinstance(v, pd.DataFrame) for v in model.get_state().values())
    assert model._aim_synth.num_rows is None  # the exact number of rows
    assert len(table) not in _sizes(model.get_state())  # also no encoded rows


@needs_aim
def test_aim_keeps_no_rows_and_no_limits_of_a_dataloader():
    data, loader = _mixed_loader()
    model = AIM(data_info=_info(), epsilon=3.0, delta=1e-6)
    model.fit(loader)
    saved = _saved(model)
    # A short value can be in the file by chance, but not many of them.
    assert sum(_is_in(v, saved) for v in data[:, 0]) < 4
    assert not _is_in(float(data[:, 0].max()), saved) and not _is_in(float(data[:, 0].min()), saved)
    assert not _is_in(0.123456789, saved)  # the exact class shares of data_info
    assert len(data) not in _sizes(model.get_state())


@needs_aim
def test_aim_a_load_does_not_train_again(tmp_path, monkeypatch):
    model = AIM(epsilon=3.0, delta=1e-6, preprocessor_eps=0.5)
    model.fit(_private_table())
    torch.save(model.get_state(), tmp_path / "aim.pt")
    loaded = AIM()
    monkeypatch.setattr(AIM, "train", lambda *a: pytest.fail("the load trained again"))
    loaded.load_state(tmp_path / "aim.pt")
    a, b = (m._aim_synth.synthesizer.project(("col1", "col2")).datavector() for m in (model, loaded))
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert loaded.epsilon == 3.0
    assert loaded.sample(20, return_dataframe=True).dtypes.equals(_private_table().dtypes)
    assert set(loaded.sample(50)[:, 1].tolist()) == {0.0, 1.0}  # the codes of the text column


@needs_aim
def test_aim_refuses_a_checkpoint_with_the_training_table():
    with pytest.raises(ValueError, match="training table"):
        AIM().load_state({"stored_data": _private_table(), "epsilon": 1.0})


@needs_aim
def test_aim_pays_for_the_limits_of_a_dataloader(monkeypatch):
    aim_module = __import__("sys").modules["stg.AIM.AIM"]
    ranges, original = [], aim_module.private_range
    monkeypatch.setattr(aim_module, "private_range", lambda v, eps, rng: ranges.append(eps) or original(v, eps, rng))
    model = AIM(data_info=_info(), epsilon=2.0, delta=1e-6)
    model.fit(_mixed_loader()[1])
    assert len(ranges) == 1 and ranges[0] > 0
    assert model._aim_synth.epsilon + sum(ranges) == pytest.approx(2.0)


@needs_aim
def test_aim_uses_the_given_domain(monkeypatch):
    aim_module = __import__("sys").modules["stg.AIM.AIM"]
    monkeypatch.setattr(aim_module, "private_range", lambda *a: pytest.fail("the domain is known"))
    model = AIM(data_info=_info(), epsilon=2.0, delta=1e-6, domain={"x_raw": (-1, 1)})
    model.fit(_mixed_loader()[1])
    assert model._aim_synth.epsilon == 2.0
    out = model.sample(300)
    assert out[:, 0].abs().max() <= 1
    table = AIM(epsilon=2.0, delta=1e-6, domain={"x": (0, 1)})  # and no preprocessor_eps
    table.fit(_private_table())
    assert table.sample(300, return_dataframe=True)["x"].between(0, 1).all()
    with pytest.raises(ValueError, match="nothing"):
        AIM(domain={"nothing": (0, 1)}).fit(_private_table())


@needs_aim
def test_aim_empty_bins_are_a_part_of_the_model():
    """If the model left them out, it would show exactly which bins have rows."""
    from torch.utils.data import DataLoader
    data, _ = _mixed_loader()
    model = AIM(data_info=_info(), epsilon=2.0, delta=1e-6, domain={"x_raw": (-100, 100)}, n_bins=15)
    model.fit(DataLoader(torch.tensor(data), batch_size=32))
    assert model._aim_synth._transformer.cardinality[0] == 15


@needs_aim
def test_aim_shows_what_the_guarantee_does_not_cover(capsys):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # as an import of stg.TabDiff does
        AIM(epsilon=1.0, delta=1e-6, preprocessor_eps=0.2).fit(_private_table())
    out = capsys.readouterr().out
    for text in ("categories of ['city', 'count']", "missing values"):
        assert text in out, text


@needs_aim
def test_aim_sample_without_n_uses_a_noisy_number_of_rows():
    model = AIM(epsilon=3.0, delta=1e-6, preprocessor_eps=0.5)
    model.fit(_private_table())
    assert len(model.sample()) == pytest.approx(600, abs=150)


@needs_aim
def test_aim_does_not_use_a_known_random_state():
    """With a known seed, a person can repeat the random choices of SmartNoise."""
    aim_module = __import__("sys").modules["stg.AIM.AIM"]
    np.random.seed(0)
    before = np.random.get_state()[1].copy()
    with aim_module._fresh_random_state():
        inside = np.random.get_state()[1].copy()
    assert not np.array_equal(inside, before)
    np.testing.assert_array_equal(np.random.get_state()[1], before)  # the caller keeps its generator


@needs_aim
def test_aim_domain_categories_that_are_not_in_the_data():
    model = AIM(epsilon=5.0, delta=1e-6, preprocessor_eps=0.5, domain={"city": ["SF", "NY", "LA"], "count": (0, 9)})
    model.fit(_private_table())
    assert model._aim_synth._transformer.cardinality[1:] == [3, 10]
    out = model.sample(300, return_dataframe=True)
    assert out.dtypes.equals(_private_table().dtypes)
    assert set(out["city"]) <= {"SF", "NY", "LA"} and out["count"].between(0, 9).all()
    with pytest.raises(ValueError, match="not in its domain"):
        AIM(epsilon=5.0, domain={"city": ["SF"]}).fit(_private_table())


@needs_aim
def test_aim_zscore_range_is_public_and_costs_nothing(monkeypatch):
    aim_module = __import__("sys").modules["stg.AIM.AIM"]
    monkeypatch.setattr(aim_module, "private_range", lambda *a: pytest.fail("the scale of a z-score is known"))
    model = AIM(data_info=_info("x_zscore"), epsilon=2.0, delta=1e-6)
    model.fit(_mixed_loader()[1])
    assert model._aim_synth.epsilon == 2.0
    assert model.sample(300)[:, 0].abs().max() <= 4


@needs_aim
@pytest.mark.parametrize("dtype", ["object", "category"])
def test_aim_keeps_no_email_address(tmp_path, dtype):
    """SmartNoise replaces each address with a random one. Our list of categories kept the real ones."""
    table = _private_table()
    table["mail"] = pd.Series([f"person{i}@example.org" for i in range(len(table))]).astype(dtype)
    model = AIM(epsilon=5.0, delta=1e-6, preprocessor_eps=1.0)
    model.fit(table)
    torch.save(model.get_state(), tmp_path / "aim.pt")
    assert b"@example.org" not in (tmp_path / "aim.pt").read_bytes()
    loaded = AIM()
    loaded.load_state(tmp_path / "aim.pt")
    out = loaded.sample(20, return_dataframe=True)
    assert out["mail"].str.contains("@").all() and not set(out["mail"]) & set(table["mail"])
    assert loaded.sample(20)[:, 3].isnan().all()  # random text has no number


@needs_aim
def test_aim_id_column_keeps_its_type():
    """SmartNoise replaces a column of row numbers with a new sequence."""
    table = _private_table().assign(row=range(5000, 5600))
    model = AIM(epsilon=5.0, delta=1e-6, preprocessor_eps=1.0)
    model.fit(table)
    out = model.sample(20, return_dataframe=True)
    assert out.dtypes.equals(table.dtypes)
    assert model.sample(20).shape == (20, 4)
