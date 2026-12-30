import pytest
import pandas as pd
import numpy as np
import torch
from stg.SMOTE.smote import sample_smote
from stg.SMOTE.smote_synthesizer import SMOTESynthesizer

def test_smote_initialization():
    model = SMOTESynthesizer()
    assert model.stored_data is None

def test_smote_fit_and_sample(sample_data):
    model = SMOTESynthesizer(k_neighbors=2) # low k for small sample data
    model.fit(sample_data)
    
    samples = model.sample(10, return_dataframe=True)
    
    assert len(samples) == 10
    assert samples.shape[1] == sample_data.shape[1]


# Missing values (#96). SMOTE interpolates numbers, so it cannot use a missing number.
# A missing category is one more category, and SMOTE keeps its share.

def _table(n=200):
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "age": rng.normal(40, 10, n),
        "fare": rng.normal(30, 5, n),
        "port": rng.choice(["S", "C"], n).astype(object),
        "label": rng.choice(["yes", "no"], n).astype(object),
    })


def test_fit_names_each_numeric_column_with_missing_values():
    df = _table()
    df.loc[:9, "age"] = np.nan
    df.loc[:4, "fare"] = np.nan
    with pytest.raises(ValueError, match=r"'age' \(10\), 'fare' \(5\).*Fill or remove"):
        SMOTESynthesizer().fit(df)


@pytest.mark.parametrize("target", [
    pd.Series(np.linspace(0, 1, 200)),
    pd.Series([0, 1] * 100, dtype="Int64"),
], ids=["float", "Int64"])
def test_fit_rejects_a_numeric_target_with_missing_values(target):
    df = _table().assign(label=target)
    df.loc[:9, "label"] = None
    with pytest.raises(ValueError, match=r"'label' \(10\)"):
        SMOTESynthesizer().fit(df)


def test_a_failed_fit_does_not_change_the_model():
    df = _table()
    df.loc[:9, "age"] = np.nan
    model = SMOTESynthesizer(random_state=0)
    with pytest.raises(ValueError, match="'age'"):
        model.fit(df)
    assert model.stored_data is None
    # The next table has another last column, so the model must find the target again.
    good = _table()[["age", "label", "port"]]
    model.fit(good)
    assert model.target_column == "port"
    assert model.categorical_features == ["label"]


def test_sample_smote_rejects_missing_numbers():
    df = _table()
    df.loc[:9, "age"] = np.nan
    with pytest.raises(ValueError, match=r"'age' \(10\)"):
        sample_smote(df, target="label")


def test_sample_smote_real_mode_keeps_missing_numbers():
    """The 'real' mode returns the input rows and does not interpolate."""
    df = _table()
    df.loc[:9, "age"] = np.nan
    result = sample_smote(df, target="label", eval_type="real")
    assert result["age"].isna().sum() == 10


@pytest.mark.parametrize("column", ["port", "label"])
def test_missing_categories_keep_their_share(column):
    df = _table()
    df.loc[:39, column] = None
    model = SMOTESynthesizer(random_state=0)
    model.fit(df)
    share = model.sample(200, return_dataframe=True)[column].isna().mean()
    assert share == pytest.approx(0.2, abs=0.1)


def test_a_number_listed_as_a_category_can_have_missing_values():
    df = _table().assign(age=np.tile([1.0, 2.0, 3.0, 4.0], 50))
    df.loc[:39, "age"] = np.nan
    model = SMOTESynthesizer(random_state=0, categorical_features=["age", "port"])
    model.fit(df)
    samples = model.sample(200, return_dataframe=True)
    assert samples["age"].isna().any()
    assert set(samples["age"].dropna()) <= {1.0, 2.0, 3.0, 4.0}


# Tables with mixed column types: flags, and the pandas types that can hold a missing value.

def _mixed_table(n=300):
    rng = np.random.default_rng(0)
    table = pd.DataFrame(rng.uniform(size=(n, 12)), columns=[f"x{i}" for i in range(12)])
    return table.assign(count=pd.array(rng.integers(0, 50, n), dtype="Int64"), flag=rng.random(n) < 0.3,
                        text=rng.choice(["p", "q"], n), label=rng.choice(["yes", "no"], n))


@pytest.mark.parametrize("flag_type", ["bool", "boolean"])
def test_a_tensor_sample_has_numbers_for_mixed_column_types(flag_type):
    df = _mixed_table().astype({"flag": flag_type})
    model = SMOTESynthesizer(random_state=0)
    model.fit(df)
    table = model.sample(50, return_dataframe=True)
    assert table.dtypes.to_dict() == df.dtypes.to_dict()
    expected = table.assign(flag=table["flag"] == True, text=table["text"] == "q", label=table["label"] == "yes")  # noqa: E712
    for tensor in (model.sample(50), model.generate(50)):
        assert tensor.dtype == torch.float32
        np.testing.assert_allclose(tensor.numpy(), expected.astype(float).to_numpy(), rtol=1e-5)


def test_the_factory_samples_a_table_with_mixed_column_types():
    from stg.tableSynthesizer import TableSynthesizer
    df = _mixed_table()
    model = TableSynthesizer("SMOTE", config={"random_state": 0})
    model.fit(df)
    assert model.sample(50, return_dataframe=True).dtypes.to_dict() == df.dtypes.to_dict()


def test_a_flag_keeps_its_share():
    """SMOTE uses a flag as a number. As a category, the rare value would become much rarer."""
    df = _mixed_table(1000)
    model = SMOTESynthesizer(random_state=0)
    model.fit(df)
    assert model.sample(1000, return_dataframe=True)["flag"].mean() == pytest.approx(0.3, abs=0.1)


@pytest.mark.parametrize("target", [
    pd.array([True, False] * 150, dtype="boolean"), np.array([True, False] * 150),
    pd.array([0, 1, 2] * 100, dtype="Int64"), pd.array(range(300), dtype="Int64"),
    pd.array(np.linspace(0, 1, 300), dtype="Float64"),
], ids=["boolean", "bool", "Int64 classes", "Int64 numbers", "Float64"])
def test_the_target_keeps_its_type(target):
    df = _mixed_table().assign(label=target)
    model = SMOTESynthesizer(random_state=0)
    model.fit(df)
    samples = model.sample(100, return_dataframe=True)["label"]
    assert samples.dtype == df["label"].dtype
    assert samples.astype(float).between(df["label"].astype(float).min(), df["label"].astype(float).max()).all()


# The label step. The standard step takes the most frequent label of the nearest rows, so a rare
# label becomes rarer (#45). With "two_rows", each label comes from one of the two source rows.

def _rare_table(kind="classes", n=1500):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "age": rng.normal(40, 10, n), "fare": rng.normal(30, 5, n),
        "port": rng.choice(["C", "Q", "S"], n, p=[0.3, 0.04, 0.66]),
        "deck": rng.choice(["a", "b", "c"], n, p=[0.5, 0.46, 0.04]),
        "sex": rng.choice(["f", "m"], n), "plan": rng.choice(["x", "y", "z"], n),
        "label": rng.choice(["yes", "no"], n),
    })
    if kind == "regression":
        return df.assign(label=rng.normal(size=n))
    if kind == "text only":
        return df.drop(columns=["age", "fare"])
    if kind == "constant numbers":
        return df.assign(age=1.0, fare=2.0)
    return df


def _samples(df, **options):
    model = SMOTESynthesizer(random_state=0, **options)
    model.fit(df)
    return model.sample(len(df), return_dataframe=True)


KINDS = ["classes", "regression", "text only", "constant numbers"]


@pytest.mark.parametrize("kind", ["classes", "regression", "text only"])
def test_two_rows_keeps_the_share_of_each_label(kind):
    df = _rare_table(kind)
    samples = _samples(df, label_method="two_rows")
    for column in ("port", "deck", "sex", "plan"):
        real, new = (t[column].value_counts(normalize=True) for t in (df, samples))
        assert set(new.index) == set(real.index)
        assert (new - real).abs().max() < 0.05
        assert (new / real).min() > 0.6


def test_two_rows_is_nearer_to_the_real_shares_if_the_numbers_are_constant():
    """All rows have the same distance here, so all of them get the same few neighbors."""
    df = _rare_table("constant numbers")

    def distance(method):
        samples = _samples(df, label_method=method)
        return sum((samples[c].value_counts(normalize=True).reindex(df[c].unique()).fillna(0)
                    - df[c].value_counts(normalize=True)).abs().sum() for c in ("port", "deck", "sex", "plan"))

    assert distance("two_rows") < 0.6 * distance("vote")


@pytest.mark.parametrize("kind", KINDS)
def test_the_vote_is_the_default(kind):
    df = _rare_table(kind)
    default = _samples(df)
    pd.testing.assert_frame_equal(default, _samples(df, label_method="vote"))
    if kind != "text only":  # there, the nearest rows are often identical, so the vote loses less
        assert (default["deck"] == "c").mean() < 0.5 * (df["deck"] == "c").mean()


@pytest.mark.parametrize("kind", ["classes", "regression"])
def test_the_label_method_does_not_change_the_numbers(kind):
    df = _rare_table(kind)
    numbers = df.select_dtypes("number").columns
    pd.testing.assert_frame_equal(_samples(df)[numbers], _samples(df, label_method="two_rows")[numbers])


@pytest.mark.parametrize("kind", ["classes", "text only", "constant numbers"])
def test_two_rows_takes_the_labels_from_rows_of_the_same_class(kind):
    df = _rare_table(kind)
    df["port"] = np.where(df["label"] == "yes", "S", "C")
    samples = _samples(df, label_method="two_rows")
    assert ((samples["port"] == "S") == (samples["label"] == "yes")).all()


def test_two_rows_works_if_the_numbers_of_a_class_are_almost_constant():
    df = _rare_table()
    small = np.random.default_rng(1).uniform(0, 1e-9, size=(len(df), 2))
    df[["age", "fare"]] = np.where((df["label"] == "yes").to_numpy()[:, None], small, df[["age", "fare"]])
    df["port"] = np.where(df["label"] == "yes", "S", "C")
    samples = _samples(df, label_method="two_rows")
    assert ((samples["port"] == "S") == (samples["label"] == "yes")).all()


@pytest.mark.parametrize("kind", ["classes", "text only"])
def test_two_rows_keeps_missing_labels_and_the_category_type(kind):
    df = _rare_table(kind)
    df["port"] = df["port"].where(df["port"] != "Q", None).astype("category")
    samples = _samples(df, label_method="two_rows")
    assert samples["port"].dtype == df["port"].dtype
    assert samples["port"].isna().mean() == pytest.approx(0.04, abs=0.02)


@pytest.mark.parametrize("kind", KINDS)
def test_two_rows_gives_the_same_samples_for_the_same_seed(kind):
    df = _rare_table(kind)
    pd.testing.assert_frame_equal(_samples(df, label_method="two_rows"), _samples(df, label_method="two_rows"))


def test_an_unknown_label_method_is_an_error():
    with pytest.raises(ValueError, match="label_method.*'vote'.*'two_rows'.*'two_row'"):
        SMOTESynthesizer(label_method="two_row")
    with pytest.raises(ValueError, match="label_method"):
        sample_smote(_table(), target="label", label_method="two_row")


def test_the_factory_passes_the_label_method():
    from stg.tableSynthesizer import TableSynthesizer
    df = _rare_table()
    model = TableSynthesizer("SMOTE", config={"random_state": 0, "label_method": "two_rows"})
    model.fit(df)
    pd.testing.assert_frame_equal(model.sample(len(df), return_dataframe=True), _samples(df, label_method="two_rows"))


def test_a_model_from_an_earlier_version_uses_the_vote():
    df = _rare_table()
    model = SMOTESynthesizer(random_state=0)
    model.fit(df)
    model.__dict__.pop("label_method", None)  # an old file does not have this value
    pd.testing.assert_frame_equal(model.sample(len(df), return_dataframe=True), _samples(df))
