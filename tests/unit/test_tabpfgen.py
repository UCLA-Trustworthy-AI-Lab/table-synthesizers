import numpy as np
import pandas as pd
import pytest
import torch

from stg.TabPFGen.tabpfgen_synthesizer import TabPFGenSynthesizer

pytestmark = pytest.mark.gpu


# ------------------------------------------------------------------
# Existing tests (preserved)
# ------------------------------------------------------------------
def test_tabpfgen_initialization():
    model = TabPFGenSynthesizer(n_sgld_steps=2)
    assert model.n_sgld_steps == 2


def test_tabpfgen_fit_and_sample(sample_data):
    model = TabPFGenSynthesizer(n_sgld_steps=3, random_state=42)
    model.fit(sample_data)

    samples = model.sample(10, return_dataframe=True)
    assert isinstance(samples, pd.DataFrame)
    assert samples.shape == (10, sample_data.shape[1])
    assert list(samples.columns) == list(sample_data.columns)


def test_tabpfgen_edit(sample_data):
    model = TabPFGenSynthesizer(n_sgld_steps=2, random_state=42)
    model.fit(sample_data)

    row = sample_data.iloc[[0]].copy()
    row["feature2"] = np.nan
    edited = model.edit(row, intervention={"target": "B"}, n_samples=4)

    assert edited.shape == (4, sample_data.shape[1])
    assert (edited["target"] == "B").all()


def test_tabpfgen_tensor_output(sample_data):
    model = TabPFGenSynthesizer(n_sgld_steps=2, random_state=42)
    model.fit(sample_data)
    tensor_samples = model.sample(6, return_dataframe=False)

    assert tensor_samples.shape[0] == 6
    assert tensor_samples.shape[1] == sample_data.shape[1]


# ------------------------------------------------------------------
# New tests
# ------------------------------------------------------------------
def test_tabpfgen_numeric_only():
    np.random.seed(42)
    df = pd.DataFrame({
        "x": np.random.randn(80),
        "y": np.random.rand(80) * 10,
        "target": np.random.randn(80),
    })
    model = TabPFGenSynthesizer(n_sgld_steps=2, random_state=42)
    model.fit(df)
    samples = model.sample(8, return_dataframe=True)
    assert samples.shape == (8, 3)
    assert pd.api.types.is_numeric_dtype(samples["x"])
    assert pd.api.types.is_numeric_dtype(samples["y"])


def test_tabpfgen_explicit_target(sample_data):
    model = TabPFGenSynthesizer(
        n_sgld_steps=2, target_column="target", random_state=42
    )
    model.fit(sample_data)
    samples = model.sample(5, return_dataframe=True)
    assert samples.shape == (5, sample_data.shape[1])
    assert "target" in samples.columns


def test_tabpfgen_regression_target():
    np.random.seed(42)
    df = pd.DataFrame({
        "feat1": np.random.randn(80),
        "feat2": np.random.rand(80),
        "value": np.random.randn(80) * 100,  # continuous target
    })
    model = TabPFGenSynthesizer(
        n_sgld_steps=2, target_column="value", random_state=42
    )
    model.fit(df)
    samples = model.sample(5, return_dataframe=True)
    assert samples.shape == (5, 3)
    assert pd.api.types.is_numeric_dtype(samples["value"])


def test_tabpfgen_reproducibility(sample_data):
    """Two runs with same seed should produce similar (not necessarily identical) output.

    SGLD injects noise at each step, so exact reproducibility depends on torch
    internals. We check that results are reasonably close (decimal=1) rather
    than bit-exact.
    """
    model1 = TabPFGenSynthesizer(n_sgld_steps=2, random_state=99)
    model1.fit(sample_data)
    s1 = model1.sample(5, return_dataframe=True)

    model2 = TabPFGenSynthesizer(n_sgld_steps=2, random_state=99)
    model2.fit(sample_data)
    s2 = model2.sample(5, return_dataframe=True)

    np.testing.assert_array_almost_equal(
        s1["feature1"].values, s2["feature1"].values, decimal=1
    )


def test_tabpfgen_custom_sgld_params(sample_data):
    model = TabPFGenSynthesizer(
        n_sgld_steps=5,
        sgld_step_size=0.05,
        sgld_noise_scale=0.02,
        random_state=42,
    )
    model.fit(sample_data)
    samples = model.sample(5, return_dataframe=True)
    assert samples.shape == (5, sample_data.shape[1])


def test_tabpfgen_factory(sample_data):
    from stg.tableSynthesizer import TableSynthesizer, DEFAULT_MODELS

    if "TabPFGen" not in DEFAULT_MODELS:
        pytest.skip("TabPFGen not registered in factory")

    ts = TableSynthesizer("TabPFGen", config={"n_sgld_steps": 2, "random_state": 42})
    ts.fit(sample_data)
    samples = ts.sample(5, return_dataframe=True)
    assert samples.shape == (5, sample_data.shape[1])


def test_tabpfgen_single_feature():
    np.random.seed(42)
    df = pd.DataFrame({
        "feat": np.random.randn(80),
        "target": np.random.choice(["A", "B"], 80),
    })
    model = TabPFGenSynthesizer(n_sgld_steps=2, random_state=42)
    model.fit(df)
    samples = model.sample(5, return_dataframe=True)
    assert samples.shape == (5, 2)


def test_tabpfgen_large_sample(sample_data):
    model = TabPFGenSynthesizer(n_sgld_steps=2, random_state=42)
    model.fit(sample_data)
    # Generate more rows than training data
    samples = model.sample(200, return_dataframe=True)
    assert samples.shape == (200, sample_data.shape[1])


# ------------------------------------------------------------------
# The TabPFN weights, errors, missing values and label codes
# ------------------------------------------------------------------
WRAPPER = "stg.TabPFGen.tabpfgen_synthesizer"


class FakeTabPFN:
    """Stands for the TabPFN library: it needs a token, unless a version without one is chosen."""

    made = []

    def __init__(self, version=None, **kwargs):
        self.version = version
        FakeTabPFN.made.append(self)

    @classmethod
    def create_default_for_version(cls, version, **kwargs):
        return cls(version)

    def fit(self, X, y):
        if self.version is None:
            raise RuntimeError("license needed")
        self.y, self.classes_ = y, np.unique(y)

    def predict_proba(self, X):
        """Always the last class."""
        return np.eye(len(self.classes_))[np.full(len(X), len(self.classes_) - 1)]

    def predict(self, X, output_type="mean", quantiles=()):
        return [np.full(len(X), self.y.max()) for _ in quantiles]


@pytest.fixture
def fake(monkeypatch):
    FakeTabPFN.made = []
    monkeypatch.setattr(f"{WRAPPER}.TABPFN_AVAILABLE", True)
    for name in ("TabPFNClassifier", "TabPFNRegressor"):
        monkeypatch.setattr(f"{WRAPPER}.{name}", FakeTabPFN, raising=False)
    monkeypatch.setattr(f"{WRAPPER}.ModelVersion", lambda version: version, raising=False)
    return FakeTabPFN


def _table(n=200):
    rng = np.random.default_rng(0)
    return pd.DataFrame({"x": rng.normal(size=n), "g": rng.choice(["a", "b"], n), "y": rng.choice(["no", "yes"], n)})


def _messages(caplog):
    return [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]


@pytest.mark.parametrize("target", ["label", "number"])
def test_tabpfgen_uses_the_open_v2_weights(fake, caplog, target):
    df = _table()
    if target == "number":
        df["y"] = np.arange(200) / 7
    model = TabPFGenSynthesizer(n_sgld_steps=2)
    model.fit(df)
    samples = model.sample(50, return_dataframe=True)
    assert [m.version for m in fake.made] == ["v2"]
    assert (samples["y"] == df["y"].max()).all()   # the answer of the fake, not of the nearest row
    assert not any("nearest" in m for m in _messages(caplog))


@pytest.mark.parametrize("target", ["label", "number"])
def test_tabpfgen_says_why_it_does_not_use_tabpfn(fake, caplog, monkeypatch, target):
    def fail(self, X, y):
        raise RuntimeError("the reason")
    monkeypatch.setattr(fake, "fit", fail)
    df = _table()
    if target == "number":
        df["y"] = np.arange(200) / 7
    model = TabPFGenSynthesizer(n_sgld_steps=2)
    model.fit(df)
    assert len(model.sample(20, return_dataframe=True)) == 20
    assert any("the reason" in m and "nearest" in m for m in _messages(caplog))


def test_tabpfgen_says_that_the_library_is_absent(caplog, monkeypatch):
    monkeypatch.setattr(f"{WRAPPER}.TABPFN_AVAILABLE", False)
    model = TabPFGenSynthesizer(n_sgld_steps=2)
    model.fit(_table())
    model.sample(5)
    assert any("not installed" in m and "nearest" in m for m in _messages(caplog))
    caplog.clear()
    model = TabPFGenSynthesizer(n_sgld_steps=2, use_tabpfn_refinement=False)
    model.fit(_table())
    model.sample(5)
    assert not any("nearest" in m for m in _messages(caplog))


def test_tabpfgen_reads_the_labels_of_tabpfn_with_missing_targets(fake):
    """The probabilities have one column for each known label, so a missing target must not move them."""
    df = _table()
    df.loc[::4, "y"] = None
    model = TabPFGenSynthesizer(n_sgld_steps=2)
    model.fit(df)
    samples = model.sample(400, return_dataframe=True)
    assert set(samples["y"].dropna()) == {"yes"}
    assert -1 not in fake.made[0].classes_
    assert samples["y"].isna().mean() == pytest.approx(0.25, abs=0.08)


@pytest.mark.parametrize("target", ["y", "x"])
def test_tabpfgen_keeps_the_share_of_missing_values(target):
    df = _table(400)
    df["whole"] = pd.array(np.arange(400) % 9, dtype="Int64")
    df["empty"] = np.nan
    for i, column in enumerate(("x", "g", "y", "whole")):
        df.loc[(np.arange(400) + i) % 10 < 3, column] = pd.NA if column == "whole" else np.nan if column == "x" else None
    model = TabPFGenSynthesizer(n_sgld_steps=2, use_tabpfn_refinement=False, target_column=target)
    model.fit(df)
    samples = model.sample(1500, return_dataframe=True)
    for column in ("x", "g", "y", "whole"):
        assert samples[column].isna().mean() == pytest.approx(0.3, abs=0.06), column
        assert samples[column].dtype == df[column].dtype
    assert samples["empty"].isna().all()
    assert set(samples["g"].dropna()) == {"a", "b"}
    assert (model._generate(20, condition={"g": "a"})["g"] == "a").all()


@pytest.mark.parametrize("target", ["code", "x"])
def test_tabpfgen_does_not_calculate_between_label_codes(target):
    rng = np.random.default_rng(0)
    codes = np.r_[np.arange(30), 3000]
    df = pd.DataFrame({"x": rng.normal(size=400), "code": rng.choice(codes, 400), "z": rng.normal(size=400)})
    info = {"transform_info": {"code": {"transformed_dtypes": {"code": "categorical"}}}}
    model = TabPFGenSynthesizer(data_info=info, use_tabpfn_refinement=False, target_column=target)
    model.fit(df)
    samples = model.sample(500, return_dataframe=True)
    assert set(samples["code"]) <= set(df["code"])
    assert samples["code"].dtype == df["code"].dtype
    assert model.is_classification_target == (target == "code")


def test_tabpfgen_warns_that_the_samples_are_almost_copies(caplog):
    TabPFGenSynthesizer().fit(_table())
    assert any("almost copies of real training rows" in m for m in _messages(caplog))


def test_tabpfgen_unknown_model_version_is_an_error(fake, monkeypatch):
    def version(name):
        raise ValueError(f"{name!r} is not a valid ModelVersion")
    monkeypatch.setattr(f"{WRAPPER}.ModelVersion", version, raising=False)
    with pytest.raises(ValueError, match="v99"):
        TabPFGenSynthesizer(model_version="v99")


@pytest.mark.parametrize("target", ["y", "x"])
def test_tabpfgen_really_uses_the_installed_tabpfn(caplog, target):
    """A download that fails gives samples too, so the other tests stay green without TabPFN."""
    pytest.importorskip("tabpfn")
    model = TabPFGenSynthesizer(n_sgld_steps=2, device="cpu", target_column=target)
    model.fit(_table(60))
    assert len(model.sample(10, return_dataframe=True)) == 10
    assert not [m for m in _messages(caplog) if "nearest" in m]


def test_tabpfgen_gives_tabpfn_only_real_labels(fake, monkeypatch):
    """The steps change the label 1 to 1.003. For TabPFN, that is a label that it does not know."""
    seen = {}
    fit, predict = fake.fit, fake.predict_proba
    monkeypatch.setattr(fake, "fit", lambda self, X, y: (seen.update(train=X), fit(self, X, y))[1])
    monkeypatch.setattr(fake, "predict_proba", lambda self, X: (seen.update(samples=X), predict(self, X))[1])
    df = _table()
    df["whole"] = np.arange(200) % 4
    model = TabPFGenSynthesizer(target_column="y")
    model.fit(df)
    model.sample(300)
    for i, column in enumerate(model.feature_columns):
        if column != "x":
            assert set(seen["samples"][:, i].round(9)) <= set(seen["train"][:, i].round(9)), column


def test_tabpfgen_draws_the_target_by_its_probability(fake, monkeypatch):
    """The most probable label for each row would remove the rare labels."""
    monkeypatch.setattr(fake, "predict_proba", lambda self, X: np.tile([0.9, 0.1], (len(X), 1)))
    monkeypatch.setattr(fake, "predict", lambda self, X, output_type, quantiles: [np.full(len(X), q) for q in quantiles])
    model = TabPFGenSynthesizer(n_sgld_steps=2)
    model.fit(_table())
    assert (model.sample(2000, return_dataframe=True)["y"] == "yes").mean() == pytest.approx(0.1, abs=0.03)
    model = TabPFGenSynthesizer(n_sgld_steps=2, target_column="x", random_state=3)
    model.fit(_table())
    values = model.sample(2000, return_dataframe=True)["x"]
    assert values.mean() == pytest.approx(0.5, abs=0.03) and values.std() == pytest.approx(0.29, abs=0.03)
    pd.testing.assert_series_equal(values, model.sample(2000, return_dataframe=True)["x"])   # the seed decides
