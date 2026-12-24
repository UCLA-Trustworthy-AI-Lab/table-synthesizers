"""The output check finds a broken synthetic table. It does not measure quality."""
import numpy as np
import pandas as pd
import pytest

from stg.output_check import check, reference

ROWS = 1000


def _table(rows=ROWS, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "x": rng.normal(size=rows), "label": rng.choice([0, 1, 2], rows, p=[0.6, 0.3, 0.1]),
        "rare": (np.arange(rows) % 50 == 0).astype(int), "constant": np.full(rows, 4.0),
        "text": rng.choice(["a", "b"], rows)})


KINDS = {"x": "continuous", "label": "categorical", "rare": "categorical", "constant": "continuous",
         "text": "categorical"}
INFO = {"transform_info": {c: {"transformed_dtypes": {c: k}} for c, k in KINDS.items()}}
REFERENCE = reference(_table(), INFO)


def _failures(samples, requested=None):
    return check(samples, REFERENCE, len(samples) if requested is None else requested)["failures"]


def test_a_good_table_passes():
    result = check(_table(seed=1), REFERENCE, ROWS)
    assert result["failures"] == []
    assert result["distribution_checks"] == "done"


def test_the_reference_can_be_written_as_json():
    import json
    assert json.loads(json.dumps(REFERENCE)) == REFERENCE


def test_float_labels_of_a_tensor_are_the_same_labels():
    samples = _table(seed=1).astype({"label": "float32", "rare": "float32"})
    assert _failures(samples) == []


def test_wrong_row_count():
    assert _failures(_table(ROWS - 1), requested=ROWS) == [
        {"column": None, "check": "row_count", "detail": "999 rows, 1000 requested"}]


def test_wrong_column_names():
    (failure,) = _failures(_table().rename(columns={"x": "y"}))
    assert (failure["column"], failure["check"]) == (None, "column_names")


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_missing_or_infinite_number(value):
    samples = _table(seed=1)
    samples.loc[5, "x"] = value
    assert ("x", "not_finite") in [(f["column"], f["check"]) for f in _failures(samples)]


@pytest.mark.parametrize("column, value", [("label", 0.516), ("label", 3), ("label", np.nan), ("text", "c")])
def test_invalid_label_is_found_and_its_value_is_not_printed(column, value):
    samples = _table(seed=1).astype({"label": float})
    samples.loc[5, column] = value
    (failure,) = _failures(samples)
    assert (failure["column"], failure["check"]) == (column, "invalid_label")
    assert failure["detail"] == "1 of 1000 values are not labels of the training input"


@pytest.mark.parametrize("scale", [0.0, 0.05, 80.0])
def test_collapsed_or_exploded_number(scale):
    samples = _table(seed=1)
    samples["x"] *= scale
    assert [(f["column"], f["check"]) for f in _failures(samples)] == [("x", "spread")]


@pytest.mark.parametrize("scale", [0.12, 9.0])
def test_a_spread_inside_the_limits_passes(scale):
    samples = _table(seed=1)
    samples["x"] *= scale
    assert _failures(samples) == []


def test_a_column_with_one_class_only():
    samples = _table(seed=1)
    samples["label"] = 1
    assert [(f["column"], f["check"]) for f in _failures(samples)] == [("label", "one_class")]


def test_one_class_is_accepted_when_the_real_share_is_95_percent_or_more():
    samples = _table(seed=1)
    samples["rare"] = 0
    assert _failures(samples) == []


def test_a_small_table_gets_no_distribution_checks():
    samples = _table(ROWS - 1, seed=1)
    samples["x"] = 0.0
    samples["label"] = 1
    result = check(samples, REFERENCE, ROWS - 1)
    assert result["failures"] == []
    assert result["distribution_checks"] == "not done: fewer than 1000 rows"
