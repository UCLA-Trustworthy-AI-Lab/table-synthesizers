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
