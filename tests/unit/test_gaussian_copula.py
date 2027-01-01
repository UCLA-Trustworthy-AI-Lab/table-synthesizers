import importlib.util
import pickle

import numpy as np
import pandas as pd
import pytest
import torch

try:
    from stg.GaussianCopula.gaussian_copula_synthesizer import (
        SDV_AVAILABLE,
        GaussianCopulaSynthesizer,
    )
except ImportError:
    SDV_AVAILABLE = False
    GaussianCopulaSynthesizer = None


@pytest.mark.skipif(importlib.util.find_spec("sdv") is None, reason="sdv not installed")
def test_sdv_installed_means_available():
    # The wrapper's import guard turns any ImportError into SDV_AVAILABLE = False,
    # which silently skips every test below. sdv 2.x removed SingleTableMetadata,
    # so the guard reported an installed sdv as missing.
    assert SDV_AVAILABLE, "sdv is installed, but the GaussianCopula wrapper failed to import it"


@pytest.mark.skipif(not SDV_AVAILABLE, reason="sdv not installed")
def test_gaussian_copula_initialization():
    model = GaussianCopulaSynthesizer()
    assert model.model is None


@pytest.mark.skipif(not SDV_AVAILABLE, reason="sdv not installed")
def test_gaussian_copula_fit_and_sample(sample_data):
    model = GaussianCopulaSynthesizer()
    model.fit(sample_data)

    samples = model.sample(10, return_dataframe=True)
    assert isinstance(samples, pd.DataFrame)
    assert samples.shape == (10, sample_data.shape[1])
    assert list(samples.columns) == list(sample_data.columns)


@pytest.mark.skipif(not SDV_AVAILABLE, reason="sdv not installed")
def test_gaussian_copula_edit(sample_data):
    model = GaussianCopulaSynthesizer()
    model.fit(sample_data)
    edited = model.edit(sample_data.iloc[[0]], intervention={"target": "A"}, n_samples=5)
    assert edited.shape == (5, sample_data.shape[1])
    assert (edited["target"] == "A").all()


# SDV looks at the name of a column. For a name such as "city", it gave invented values (sdtype "city").

needs_sdv = pytest.mark.skipif(not SDV_AVAILABLE, reason="sdv not installed")


def _named_table(n=300):
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "x": rng.normal(size=n), "city": rng.choice(["Rome", "Oslo", "Lima"], n, p=[0.6, 0.3, 0.1]),
        "state": rng.choice(["a", "b"], n), "zipcode": rng.choice([10001, 90210, 60601], n),
        "latitude": rng.uniform(40, 50, n), "email": [f"p{i}@real.example" for i in range(n)]})


def _fit(df, info=None):
    model = GaussianCopulaSynthesizer(data_info=info)
    model.fit(df.copy())
    return model


@needs_sdv
def test_a_column_name_does_not_give_invented_labels():
    df = _named_table()
    samples = _fit(df).sample(500, return_dataframe=True)
    for column in ("city", "state", "zipcode"):
        assert set(samples[column]) == set(df[column])
        assert samples[column].dtype == df[column].dtype
    assert (samples["city"] == "Rome").mean() == pytest.approx(0.6, abs=0.12)
    assert samples["latitude"].between(39, 51).all()


@needs_sdv
def test_a_tensor_has_no_missing_values_for_such_a_column():
    df = _named_table()[["x", "city", "zipcode"]]
    assert not torch.isnan(_fit(df).sample(100)).any()


@needs_sdv
def test_real_emails_do_not_come_into_the_samples(caplog):
    """Almost each row has a different value, so the real values could identify a person."""
    df = _named_table()
    with caplog.at_level("WARNING"):
        samples = _fit(df).sample(300, return_dataframe=True)
    assert not set(samples["email"]) & set(df["email"])
    invented, real = [r.getMessage() for r in caplog.records if r.getMessage().startswith("GaussianCopula:")]
    assert "'email'" in invented and "invented" in invented and "'city'" not in invented
    assert "'city', 'state', 'zipcode'" in real and "real" in real and "email" not in real
    assert "Rome" not in invented + real and "real.example" not in invented + real


@needs_sdv
def test_no_warning_for_a_table_without_such_names(caplog):
    with caplog.at_level("WARNING"):
        _fit(_named_table()[["x", "latitude"]].assign(group=["a", "b", "c"] * 100))
    assert not [r for r in caplog.records if r.getMessage().startswith("GaussianCopula:")]


@needs_sdv
def test_data_info_decides_what_is_a_label_and_what_is_a_number():
    """The format of main.py. The codes have gaps, so a calculation between them gives a wrong code."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"city_classLabels": rng.choice([0, 4, 9], 300), "group_classLabels": rng.integers(0, 60, 300) * 10,
                       "postcode_zscore": rng.normal(size=300), "y_zscore": rng.normal(size=300)})
    info = {"transform_info": {c: {"transformed_dtypes": {
        c: "categorical" if c.endswith("Labels") else "continuous"}} for c in df}}
    samples = _fit(df, info).sample(400, return_dataframe=True)
    for column in ("city_classLabels", "group_classLabels"):
        assert set(samples[column]) <= set(df[column])
    assert samples["postcode_zscore"].std() == pytest.approx(1, abs=0.3)


@needs_sdv
@pytest.mark.parametrize("column", ["latitude", "city", "email"])
def test_a_table_with_one_such_column_trains(column):
    """If each value is different, SDV can take the column as the key of the table."""
    df = _named_table()[[column, "x"]]
    assert _fit(df).sample(50, return_dataframe=True).shape == (50, 2)


@needs_sdv
def test_real_emails_of_a_very_small_table_do_not_come_into_the_samples():
    df = _named_table(12)[["x", "email"]]
    assert not set(_fit(df).sample(50, return_dataframe=True)["email"]) & set(df["email"])


@needs_sdv
def test_a_table_with_numbers_as_column_names_trains():
    df = pd.DataFrame({0: np.arange(60) / 7, 1: ["a", "b", "c"] * 20})
    samples = _fit(df).sample(30, return_dataframe=True)
    assert list(samples.columns) == [0, 1] and set(samples[1]) <= {"a", "b", "c"}


@needs_sdv
def test_a_label_in_data_info_with_such_a_name_gives_the_warning_too(caplog):
    df = pd.DataFrame({"email_classLabels": np.arange(100), "y_zscore": np.arange(100) / 7})
    info = {"transform_info": {"email": {"transformed_dtypes": {"email_classLabels": "categorical"}}}}
    with caplog.at_level("WARNING"):
        samples = _fit(df, info).sample(50, return_dataframe=True)
    assert set(samples["email_classLabels"]) <= set(range(100))
    assert any("real values" in r.getMessage() and "'email_classLabels'" in r.getMessage() for r in caplog.records)


def _numbers():
    rng = np.random.default_rng(0)
    return pd.DataFrame({"a_zscore": rng.normal(size=200), "b_zscore": rng.normal(size=200),
                         "c_classLabels": rng.integers(0, 3, 200)})


def _trained(**config):
    model = GaussianCopulaSynthesizer(**config)
    model.fit(_numbers())
    return model


@needs_sdv
def test_each_training_gives_new_rows():
    """SDV sets a fixed seed at the first sample, so each run of main.py gave the same rows."""
    assert not torch.equal(_trained().sample(20), _trained().sample(20))


@needs_sdv
def test_a_saved_model_gives_new_rows_each_time_it_is_opened():
    model = _trained()
    for _ in range(2):   # also after the model made samples
        saved = pickle.dumps(model)
        assert not torch.equal(pickle.loads(saved).sample(20), pickle.loads(saved).sample(20))
        model.sample(5)


@needs_sdv
def test_a_seed_repeats_the_rows():
    first, second, other = (_trained(seed=seed) for seed in (7, 7, 8))   # the seed is set again by each training
    rows = [_trained(seed=seed).sample(20) for seed in (7, 7, 8)]
    assert torch.equal(rows[0], rows[1]) and not torch.equal(rows[0], rows[2])
    np.random.seed(3)
    again = first.sample(20)
    np.random.seed(3)
    assert torch.equal(again, second.sample(20))
    assert not torch.equal(other.sample(20), other.sample(20))   # two calls continue, and do not repeat


@needs_sdv
def test_rows_with_a_condition_are_new_too():
    rows = [_trained()._generate(20, {"c_classLabels": 1}) for _ in range(2)]
    assert (rows[0]["c_classLabels"] == 1).all() and not rows[0].equals(rows[1])
