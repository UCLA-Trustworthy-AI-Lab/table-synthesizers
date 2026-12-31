import numpy as np
import pandas as pd
import pytest
import torch

try:
    from stg.TabPFNUnsupervised.tabpfn_unsupervised_synthesizer import (
        TabPFNUnsupervisedSynthesizer,
        TABPFN_EXTENSIONS_AVAILABLE,
    )
except ImportError:
    TABPFN_EXTENSIONS_AVAILABLE = False

pytestmark = pytest.mark.gpu


# ------------------------------------------------------------------
# Availability
# ------------------------------------------------------------------
def test_tabpfn_unsupervised_availability():
    """Verify that the availability flag is a boolean."""
    assert isinstance(TABPFN_EXTENSIONS_AVAILABLE, bool)


# ------------------------------------------------------------------
# Tests that require tabpfn-extensions
# ------------------------------------------------------------------
@pytest.mark.skipif(
    not TABPFN_EXTENSIONS_AVAILABLE,
    reason="tabpfn / tabpfn-extensions not installed",
)
class TestTabPFNUnsupervisedWithDeps:

    def test_init(self):
        model = TabPFNUnsupervisedSynthesizer()
        assert model.t == 1.0
        assert model.n_permutations == 3
        assert model.stored_data is None

    def test_custom_params(self):
        model = TabPFNUnsupervisedSynthesizer(t=0.5, n_permutations=5)
        assert model.t == 0.5
        assert model.n_permutations == 5

    def test_fit_and_sample(self, sample_data):
        model = TabPFNUnsupervisedSynthesizer(t=1.0, n_permutations=1)
        model.fit(sample_data)

        samples = model.sample(10, return_dataframe=True)
        assert isinstance(samples, pd.DataFrame)
        assert samples.shape == (10, sample_data.shape[1])
        assert list(samples.columns) == list(sample_data.columns)

    def test_numeric_only(self):
        np.random.seed(42)
        df = pd.DataFrame({
            "a": np.random.randn(80),
            "b": np.random.rand(80) * 100,
        })
        model = TabPFNUnsupervisedSynthesizer(t=1.0, n_permutations=1)
        model.fit(df)
        samples = model.sample(8, return_dataframe=True)
        assert samples.shape == (8, 2)
        assert pd.api.types.is_numeric_dtype(samples["a"])

    def test_dtypes_preserved(self, sample_data):
        model = TabPFNUnsupervisedSynthesizer(t=1.0, n_permutations=1)
        model.fit(sample_data)
        samples = model.sample(5, return_dataframe=True)

        assert pd.api.types.is_numeric_dtype(samples["feature1"])
        assert pd.api.types.is_numeric_dtype(samples["feature2"])
        # Categorical column restored to string
        assert all(isinstance(v, str) for v in samples["target"])

    def test_sample_tensor(self, sample_data):
        model = TabPFNUnsupervisedSynthesizer(t=1.0, n_permutations=1)
        model.fit(sample_data)
        tensor_out = model.sample(6, return_dataframe=False)
        assert isinstance(tensor_out, torch.Tensor)
        assert tensor_out.shape[0] == 6

    def test_single_column(self):
        np.random.seed(42)
        df = pd.DataFrame({"x": np.random.randn(50)})
        model = TabPFNUnsupervisedSynthesizer(t=1.0, n_permutations=1)
        model.fit(df)
        samples = model.sample(5, return_dataframe=True)
        assert samples.shape == (5, 1)

    def test_factory(self, sample_data):
        from stg.tableSynthesizer import DEFAULT_MODELS

        if "TabPFNUnsupervised" not in DEFAULT_MODELS:
            pytest.skip("TabPFNUnsupervised not registered in factory")

        from stg.tableSynthesizer import TableSynthesizer

        ts = TableSynthesizer(
            "TabPFNUnsupervised", config={"t": 1.0, "n_permutations": 1}
        )
        ts.fit(sample_data)
        samples = ts.sample(5, return_dataframe=True)
        assert samples.shape == (5, sample_data.shape[1])

    def test_rejects_dataloader(self):
        model = TabPFNUnsupervisedSynthesizer()
        tensor_data = torch.randn(100, 3)
        dataset = torch.utils.data.TensorDataset(tensor_data)
        loader = torch.utils.data.DataLoader(dataset, batch_size=32)
        with pytest.raises(ValueError, match="DataFrame"):
            model.fit(loader)

    def test_decode_samples(self, sample_data):
        model = TabPFNUnsupervisedSynthesizer(t=1.0, n_permutations=1)
        model.fit(sample_data)
        tensor_out = model.generate(5)
        decoded = model.decode_samples(tensor_out)
        assert isinstance(decoded, pd.DataFrame)
        assert decoded.shape[0] == 5


    # The default TabPFN weights (v3.5 in tabpfn 10) need a license that a
    # person accepts in a browser, so CI and jobs cannot download them (#44).
    def test_default_uses_the_open_v2_weights(self):
        assert TabPFNUnsupervisedSynthesizer().model_version == "v2"

    def test_fit_builds_both_models_with_the_chosen_version(self, sample_data, monkeypatch):
        from stg.TabPFNUnsupervised import tabpfn_unsupervised_synthesizer as module

        versions = []
        for cls in (module.TabPFNClassifier, module.TabPFNRegressor):
            original = cls.create_default_for_version.__func__

            def spy(klass, version, *args, _original=original, **kwargs):
                versions.append((klass.__name__, str(version.value)))
                return _original(klass, version, *args, **kwargs)

            monkeypatch.setattr(cls, "create_default_for_version", classmethod(spy))
        TabPFNUnsupervisedSynthesizer(t=1.0, n_permutations=1).fit(sample_data)
        assert sorted(versions) == [("TabPFNClassifier", "v2"), ("TabPFNRegressor", "v2")]

    def test_unknown_model_version_is_an_error(self):
        with pytest.raises(ValueError, match="model_version.*v2"):
            TabPFNUnsupervisedSynthesizer(model_version="v9")

    def test_state_keeps_the_model_version(self):
        model = TabPFNUnsupervisedSynthesizer(model_version="v2.5")
        state = model.get_state()
        assert state["model_version"] == "v2.5"
        other = TabPFNUnsupervisedSynthesizer()
        other.load_state(state)
        assert other.model_version == "v2.5"


# ------------------------------------------------------------------
# Test that runs when deps are NOT available
# ------------------------------------------------------------------
@pytest.mark.skipif(
    TABPFN_EXTENSIONS_AVAILABLE,
    reason="Test only runs when tabpfn-extensions is NOT installed",
)
def test_tabpfn_unsupervised_raises_without_deps():
    from stg.TabPFNUnsupervised.tabpfn_unsupervised_synthesizer import (
        TabPFNUnsupervisedSynthesizer,
    )

    with pytest.raises(ImportError, match="tabpfn"):
        TabPFNUnsupervisedSynthesizer()


# ------------------------------------------------------------------
# Labels, whole numbers and missing values
# ------------------------------------------------------------------
class FakeUnsupervised:
    """Stands for TabPFNUnsupervisedModel: it copies rows, with the same rules for the output as the library.

    The library decides by itself that a column with few values has labels. For labels, it gives the
    position of the label (0, 1, 2 for 1.5, 2.5, 9.5). For more than 10 labels, it gives decimals.
    """

    def __init__(self, *models):
        self.categorical_features = []

    def set_categorical_features(self, columns):
        self.categorical_features = list(columns)

    def fit(self, X):
        assert not np.isnan(X).any() and X.shape[1] > 0
        self.X = X
        few = [i for i in range(X.shape[1]) if len(np.unique(X[:, i])) <= 10]
        self.categorical_features = sorted({*self.categorical_features, *few})

    def generate_synthetic_data(self, n_samples, **kwargs):
        rng = np.random.default_rng(1)
        out = self.X[rng.integers(0, len(self.X), n_samples)].copy()
        for i in range(out.shape[1]):
            values = np.unique(self.X[:, i])
            if i in self.categorical_features and len(values) <= 10:
                out[:, i] = np.searchsorted(values, out[:, i])
            else:
                out[:, i] += rng.uniform(-0.45, 0.45, n_samples)
        return torch.tensor(out)


class _FakeEstimator:
    @staticmethod
    def create_default_for_version(version, **kwargs):
        return None


@pytest.fixture(params=["stand-in", "library"])
def new_model(request, monkeypatch):
    """Make a model: with the stand-in on each computer, and with the real library where it is installed."""
    from stg.TabPFNUnsupervised import tabpfn_unsupervised_synthesizer as module

    if request.param == "library" and not TABPFN_EXTENSIONS_AVAILABLE:
        pytest.skip("tabpfn / tabpfn-extensions not installed")
    if request.param == "stand-in":
        monkeypatch.setattr(module, "TABPFN_EXTENSIONS_AVAILABLE", True)
        monkeypatch.setattr(module.TabPFNUnsupervisedSynthesizer, "_check_version", staticmethod(lambda v: v))
        for name, fake in {"ModelVersion": str, "TabPFNClassifier": _FakeEstimator, "TabPFNRegressor": _FakeEstimator,
                           "TabPFNUnsupervisedModel": FakeUnsupervised}.items():
            monkeypatch.setattr(module, name, fake, raising=False)
    return lambda **kwargs: module.TabPFNUnsupervisedSynthesizer(n_permutations=1, device="cpu", **kwargs)


def _sample(model, df, n=200):
    torch.manual_seed(0)
    model.fit(df)
    return model.sample(n, return_dataframe=True)


def test_a_number_column_with_few_values_keeps_its_values(new_model):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=150), "rooms": rng.choice([5, 10], 150),
                       "rate": rng.choice([1.5, 2.5, 9.5], 150), "same": 7, "flag": rng.choice([True, False], 150)})
    samples = _sample(new_model(), df)
    for column in ("rooms", "rate", "same", "flag"):
        assert set(samples[column]) == set(df[column]), column
        assert samples[column].dtype == df[column].dtype


def test_label_codes_from_data_info_are_real_codes(new_model):
    rng = np.random.default_rng(0)
    many = np.arange(15) * 10
    df = pd.DataFrame({"x": rng.normal(size=150), "code": rng.choice([0, 4, 8, 40], 150), "many": rng.choice(many, 150)})
    info = {"transform_info": {c: {"transformed_dtypes": {c: "categorical"}} for c in ("code", "many")}}
    samples = _sample(new_model(data_info=info), df)
    assert set(samples["code"]) == {0, 4, 8, 40}
    assert set(samples["many"]) <= set(many)


def test_whole_numbers_are_rounded(new_model, request):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=200), "age": rng.integers(18, 80, 200)})
    samples = _sample(new_model(), df, 2000 if "stand-in" in request.node.name else 300)
    assert samples["age"].dtype == df["age"].dtype
    if "stand-in" in request.node.name:   # the noise of the stand-in is less than 0.5, so rounding removes it
        assert set(samples["age"]) <= set(df["age"])
        assert samples["age"].mean() == pytest.approx(df["age"].mean(), abs=1.6)


def test_a_number_is_never_outside_the_range_of_the_training(new_model, monkeypatch):
    """TabPFN can give a number far outside, for example a negative price (1 row of 1000)."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"price": rng.uniform(1100, 60000, 200), "age": rng.integers(18, 65, 200),
                       "bonus": rng.uniform(5, 9, 200)})
    df.loc[:19, "bonus"] = np.nan
    model = new_model()
    torch.manual_seed(0)
    model.fit(df)
    generate = model.model.generate_synthetic_data

    def with_extreme_rows(*args, **kwargs):
        out = torch.as_tensor(generate(*args, **kwargs)).clone()
        for i, (_, kind, _) in enumerate(model._plan):
            out[:2, i] = torch.tensor([-16873.0, 113762.0] if kind == "number" else [0.0, 0.0])
        return out

    monkeypatch.setattr(model.model, "generate_synthetic_data", with_extreme_rows)
    samples = model.sample(200, return_dataframe=True)
    for name in ("price", "age", "bonus"):
        assert samples[name].iloc[0] == df[name].min() and samples[name].iloc[1] == df[name].max(), name
        assert samples[name].dropna().between(df[name].min(), df[name].max()).all(), name
    assert samples["bonus"].isna().any()   # a missing value stays missing
    assert samples["price"].nunique() > 100   # the other rows do not change


def test_missing_values_stay_missing(new_model):
    n = 200
    rng = np.random.default_rng(0)
    gap = rng.random((n, 5)) < 0.3
    df = pd.DataFrame({
        "x": np.where(gap[:, 0], np.nan, rng.normal(size=n)),
        "g": pd.Series(rng.choice(["a", "b"], n)).mask(gap[:, 1]),
        "many": pd.Series(rng.choice(list("abcdefghijklmn"), n)).mask(gap[:, 2]),
        "whole": pd.Series(rng.integers(0, 50, n)).astype("Int64").mask(gap[:, 3]),
        "few": pd.Series(rng.choice([5.0, 10.0], n)).mask(gap[:, 4]),
        "empty": np.nan, "full": rng.normal(size=n)})
    samples = _sample(new_model(), df, 400)
    for column in ("x", "g", "many", "whole", "few"):
        assert samples[column].isna().mean() == pytest.approx(0.3, abs=0.12), column
        assert samples[column].dtype == df[column].dtype
    assert set(samples["g"].dropna()) == {"a", "b"} and set(samples["few"].dropna()) == {5.0, 10.0}
    assert samples["empty"].isna().all() and not samples["full"].isna().any()
    assert list(samples.columns) == list(df.columns)


def test_text_labels_keep_their_type(new_model):
    df = pd.DataFrame({"x": np.arange(120) / 7, "mixed": pd.Series([1, "1", 2] * 40, dtype=object),
                       "kind": pd.Categorical(["b", "a"] * 60, categories=["b", "a", "unused"])})
    samples = _sample(new_model(), df)
    assert {type(v) for v in samples["mixed"]} <= {int, str} and set(samples["mixed"]) == {1, "1", 2}
    assert samples["kind"].dtype == df["kind"].dtype


def test_a_table_with_only_one_value_in_each_column(new_model):
    df = pd.DataFrame({"a": [3] * 30, "b": ["z"] * 30})
    assert _sample(new_model(), df, 5).equals(df.head(5))


def test_a_saved_model_gives_real_labels(new_model):
    df = pd.DataFrame({"x": np.arange(120) / 7, "rooms": [5, 10] * 60, "kind": pd.Categorical(["a", "b"] * 60),
                       "whole": pd.array([1, 2, None] * 40, dtype="Int64")})
    model = new_model()
    _sample(model, df)
    for state in (model.get_state(), {**model.get_state(), "label_encoders": {}, "dtypes": {"kind": "category"}}):   # the second one is an older file
        other = new_model()
        other.load_state(state)
        samples = other.sample(50, return_dataframe=True)
        assert set(samples["rooms"]) == {5, 10}
        assert (samples.dtypes == df.dtypes).all()
