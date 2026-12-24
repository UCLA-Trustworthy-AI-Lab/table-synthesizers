"""TabSyn and TabDiff must model class labels as categories, not as numbers (#87).

main.py gives whole-number class labels, and data_info says which columns are
categorical. These tests run real, short training in a subprocess.
"""
import numpy as np
import pandas as pd
import pytest
import torch

from stg.tableSynthesizer import DEFAULT_MODELS, TableSynthesizer

MODELS = ["TabSyn", "TabDiff"]
N_ROWS = 200


def _data_info(df, categorical):
    info = {}
    for i, col in enumerate(df.columns):
        kind = "categorical" if col in categorical else "continuous"
        dist = df[col].value_counts(normalize=True).sort_index().tolist() if col in categorical else []
        info[col] = {"original_dtype": kind, "start_idx": i, "end_idx": i + 1,
                     "transformed_dtypes": {col: kind}, "empirical_dist": dist}
    return {"transform_info": info, "encoded_width": df.shape[1]}


def _fit_and_sample(model, df, categorical=None, n=60, epochs=3):
    if model not in DEFAULT_MODELS:
        pytest.skip(f"{model} is not installed in this environment")
    torch.manual_seed(0)
    np.random.seed(0)
    info = _data_info(df, categorical) if categorical else None
    try:
        synthesizer = TableSynthesizer(model, {"epochs": epochs}, info)
    except ImportError as exc:
        pytest.skip(f"{model}: {exc}")
    synthesizer.fit(df.copy())
    try:
        return synthesizer.model.sample(n, return_dataframe=True)
    finally:
        synthesizer.model.cleanup()


def _numbers(rng):
    return {"x": rng.normal(size=N_ROWS), "z": rng.normal(size=N_ROWS)}


@pytest.mark.parametrize("model", MODELS)
def test_integer_labels_stay_valid_also_for_a_class_target(model):
    rng = np.random.default_rng(0)
    # Labels with gaps: rounding a number cannot give a valid result by chance.
    df = pd.DataFrame({**_numbers(rng), "group": rng.choice([0, 3, 7, 20], N_ROWS),
                       "target": rng.choice([2, 9], N_ROWS)})
    out = _fit_and_sample(model, df, ["group", "target"])
    assert list(out.columns) == list(df.columns)
    for col in ("group", "target"):
        assert set(out[col]) <= set(df[col])
        assert out[col].dtype == df[col].dtype


@pytest.mark.parametrize("model", MODELS)
def test_text_labels_come_back_as_the_same_text(model):
    rng = np.random.default_rng(0)
    # "01" and "1" are different labels. A CSV round trip must not change them to numbers.
    df = pd.DataFrame({"code": rng.choice(["01", "1", "2"], N_ROWS), **_numbers(rng)})
    out = _fit_and_sample(model, df)
    assert set(out["code"]) <= {"01", "1", "2"}


@pytest.mark.parametrize("model", MODELS)
def test_a_table_with_only_labels_trains(model):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.integers(0, 3, N_ROWS), "b": rng.integers(0, 4, N_ROWS),
                       "target": rng.integers(0, 2, N_ROWS)})
    out = _fit_and_sample(model, df, list(df.columns))
    for col in df:
        assert set(out[col]) <= set(df[col])


@pytest.mark.parametrize("model", MODELS)
def test_labels_that_occur_once_do_not_stop_the_training(model):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({**_numbers(rng), "rare": rng.integers(0, 3, N_ROWS), "y": rng.normal(size=N_ROWS)})
    # The last row, and enough single rows that some are always in the test split.
    df.loc[df.index[-60:], "rare"] = np.arange(100, 160)
    out = _fit_and_sample(model, df, ["rare"])
    assert set(out["rare"]) <= set(df["rare"])


def test_tabdiff_label_shares_are_correct_after_short_training():
    # TabDiff samples from averaged (EMA) weights. The random start weights must not stay in them (#108).
    rng = np.random.default_rng(0)
    df = pd.DataFrame({**_numbers(rng), "flag": (np.arange(N_ROWS) % 10 == 0).astype(int),
                       "y": rng.normal(size=N_ROWS)})
    out = _fit_and_sample("TabDiff", df, ["flag"], n=1000, epochs=50)
    assert out["flag"].mean() == pytest.approx(0.1, abs=0.1)
