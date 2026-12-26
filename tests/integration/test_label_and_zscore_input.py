"""CTGAN, PATECTGAN and TVAE must accept the main.py format: labels in 1 column, and z-scores (#85).

The networks need one-hot categories and numbers in [-1, 1]. These tests give them
neither, and check that the output comes back in the format of the input.
"""
import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from stg.CTGAN.data_sampler import DataSampler
from stg.tableSynthesizer import TableSynthesizer

CONFIGS = {
    "CTGAN": {"epochs": 2, "batch_size": 50, "verbose": False},
    "PATECTGAN": {"epochs": 2, "batch_size": 50, "warm_start_steps": 50, "verbose": False},
    "TVAE": {"epochs": 2, "batch_size": 50},
}
MODELS = list(CONFIGS)
LABELS = [3, 7, 20]


def _config(model, df):
    """PATECTGAN cannot show the exact limits of the data (#114), so these tests give them as public facts."""
    if model != "PATECTGAN":
        return CONFIGS[model]
    return {**CONFIGS[model], "domain": {c: (df[c].min(), df[c].max()) for c in ("x", "constant") if c in df}}


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
    np.random.seed(0)


def _table():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=300) * 5 + 40, "group": rng.choice(LABELS, 300),
                       "constant": np.full(300, 8.0), "flag": rng.integers(0, 2, 300)})
    info = {}
    for i, col in enumerate(df):
        kind = "categorical" if col in ("group", "flag") else "continuous"
        dist = df[col].value_counts(normalize=True).sort_index().tolist() if kind == "categorical" else []
        info[col] = {"original_dtype": kind, "start_idx": i, "end_idx": i + 1,
                     "transformed_dtypes": {col: kind}, "empirical_dist": dist}
    return df, {"transform_info": info, "encoded_width": df.shape[1]}


def _loader(df):
    return DataLoader(torch.tensor(df.values, dtype=torch.float32), batch_size=32, shuffle=True)


def _check(out, df):
    assert tuple(out.shape) == (200, df.shape[1])
    out = pd.DataFrame(out.numpy(), columns=df.columns)
    assert set(out["group"]) <= set(LABELS) and out["group"].nunique() > 1
    assert set(out["flag"]) <= {0, 1}
    assert (out["constant"] == 8).all()
    # Float32 rounding can go a little over the limit.
    assert out["x"].between(df["x"].min() - 1e-3, df["x"].max() + 1e-3).all()
    assert out["x"].nunique() > 1


@pytest.mark.parametrize("model", MODELS)
def test_output_has_the_format_of_the_input(model):
    df, info = _table()
    synthesizer = TableSynthesizer(model, _config(model, df), info)
    synthesizer.fit(_loader(df))
    _check(synthesizer.sample(200), df)


@pytest.mark.parametrize("model", MODELS)
def test_a_loaded_model_gives_the_same_format(model, tmp_path):
    df, info = _table()
    trained = TableSynthesizer(model, _config(model, df), info)
    trained.fit(_loader(df))
    torch.save(trained.get_checkpoint(), tmp_path / "model.pt")
    loaded = TableSynthesizer(model, _config(model, df), info)
    loaded.load_checkpoint(tmp_path / "model.pt")
    _check(loaded.sample(200), df)


@pytest.mark.parametrize("model", MODELS)
def test_a_second_fit_works(model):
    df, info = _table()
    synthesizer = TableSynthesizer(model, _config(model, df), info)
    synthesizer.fit(_loader(df))
    synthesizer.fit(_loader(df))
    _check(synthesizer.sample(200), df)


@pytest.mark.parametrize("model", MODELS)
def test_dataframe_output_stays_in_the_real_range(model):
    df = pd.DataFrame({"x": np.linspace(100, 200, 300), "c": np.random.choice(["a", "b"], 300)})
    synthesizer = TableSynthesizer(model, _config(model, df))
    synthesizer.fit(df)
    out = synthesizer.sample(200, return_dataframe=True)
    assert out["x"].between(100 - 1e-3, 200 + 1e-3).all()
    assert set(out["c"]) <= {"a", "b"}


@pytest.mark.parametrize("model", MODELS)
def test_a_missing_number_gives_a_clear_error(model):
    df, info = _table()
    df.loc[5, "x"] = np.nan
    with pytest.raises(ValueError, match="'x'.*missing"):
        TableSynthesizer(model, _config(model, df), info).fit(_loader(df))


def test_the_sampler_uses_the_real_class_shares():
    """The row count was multiplied by the number of categorical columns, so class 0 came too often."""
    class Column:
        is_categorical, output_width = True, 2

    labels = torch.tensor(np.random.random((3000, 3)) < [0.5, 0.5, 0.01]).long()
    one_hot = torch.nn.functional.one_hot(labels, 2).flatten(1).float()
    sampler = DataSampler(DataLoader(one_hot, batch_size=32), [Column] * 3)
    real = one_hot.mean(0).reshape(3, 2).numpy()
    np.testing.assert_allclose(sampler._discrete_column_category_prob, real, atol=1e-6)
    _, _, column, category = sampler.sample_condvec(30000)
    assert (category[column == 0] == 0).mean() == pytest.approx(real[0, 0], abs=0.03)


def test_a_sampler_without_rows_draws_the_classes_with_the_same_shares():
    """A kept model must not hold the training rows. The class counts are sufficient to sample."""
    class Column:
        def __init__(self, width):
            self.output_width, self.is_categorical = width, True

    classes = np.array([0] * 600 + [1] * 300 + [2] * 100)
    table = np.hstack([np.eye(4)[classes], np.eye(2)[classes % 2]]).astype("float32")
    sampler = DataSampler(DataLoader(torch.tensor(table), batch_size=100), [Column(4), Column(2)])
    small = sampler.without_rows()
    assert small._cached_data is None and sampler._cached_data is not None

    share = small.sample_original_condvec(40_000).mean(axis=0) * 2   # each column in half of the draws
    np.testing.assert_allclose(share, [0.6, 0.3, 0.1, 0, 0.7, 0.3], atol=0.03)
    assert share[3] == 0   # a class with no rows is never drawn, as with the rows
