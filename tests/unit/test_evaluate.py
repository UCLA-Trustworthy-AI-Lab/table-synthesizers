"""The evaluation of a run must see what is wrong with a synthetic table (#60, #45)."""
import json

import numpy as np
import pandas as pd
import pytest

from stg import evaluate as ev


def _table(rows, seed):
    rng = np.random.default_rng(seed)
    x, g = rng.normal(size=rows), rng.integers(0, 3, rows)
    y = 2 * x + g + rng.normal(0, 0.3, rows)
    return pd.DataFrame({"x_z": x, "g_l": g, "y_z": y, "c_l": (y > 1).astype(int)})


INFO = {"transform_info": {n: {"transformed_dtypes": {n + s: k}} for n, s, k in (
    ("x", "_z", "continuous"), ("g", "_l", "categorical"), ("y", "_z", "continuous"), ("c", "_l", "categorical"))}}
TRAIN, HOLDOUT = _table(800, 0), _table(400, 1)


def _shuffled(table):
    rng = np.random.default_rng(5)
    return pd.DataFrame({c: rng.permutation(table[c]) for c in table})


def test_new_rows_of_the_same_source_are_good_and_private():
    out = ev.evaluate(TRAIN, HOLDOUT, _table(800, 2), INFO, "c")
    assert out["fidelity"]["column_distance_mean"] < 0.1
    assert out["fidelity"]["correlation_difference_mean"] < 0.07
    assert out["fidelity"]["sdmetrics_quality_score"] > 0.9
    assert out["utility"]["tstr"]["f1_macro"] > 0.85
    assert abs(out["utility"]["tstr"]["f1_macro"] - out["utility"]["trtr"]["f1_macro"]) < 0.08
    assert 0.4 < out["privacy"]["closer_to_train_share"] < 0.6
    assert out["privacy"]["exact_copy_rate"] == 0


def test_shuffled_columns_have_good_columns_but_no_relations():
    """The noise check of the integration tests cannot see this (#45)."""
    good, bad = (ev.evaluate(TRAIN, HOLDOUT, t, INFO, "c") for t in (_table(800, 2), _shuffled(TRAIN)))
    assert bad["fidelity"]["column_distance_mean"] < 0.1
    assert bad["fidelity"]["correlation_difference_mean"] > 3 * good["fidelity"]["correlation_difference_mean"]
    assert bad["utility"]["tstr"]["roc_auc_macro"] < 0.65 < 0.9 < bad["utility"]["trtr"]["roc_auc_macro"]


def test_a_copy_of_the_training_rows_is_found():
    out = ev.evaluate(TRAIN, HOLDOUT, TRAIN.astype(np.float32), INFO)["privacy"]
    assert out["exact_copy_rate"] == 1 and out["exact_copy_rate_holdout"] == 0
    assert out["closer_to_train_share"] > 0.7


def test_regression_beats_the_baseline_with_good_data_only():
    good, bad = (ev.evaluate(TRAIN, HOLDOUT, t, INFO, "y")["utility"] for t in (_table(800, 2), _shuffled(TRAIN)))
    assert good["task"] == "regression"
    assert good["tstr"]["rmse"] < 0.5 * good["baseline"]["rmse"]
    assert bad["tstr"]["r2"] < 0.2 < 0.8 < good["tstr"]["r2"]


def test_a_broken_table_gives_reasons_and_valid_json():
    broken = _table(300, 3).assign(c_l=1, x_z=np.nan)
    broken.loc[:200, "x_z"] = 0.0
    out = ev.evaluate(TRAIN, HOLDOUT, broken, INFO, "c")
    json.dumps(out, allow_nan=False)
    assert "one class" in out["utility"]["tstr"]["reason"] and out["utility"]["trtr"]["f1_macro"] > 0.8
    assert out["rows_with_missing_values"]["synthetic"] == 99
    empty = ev.evaluate(TRAIN, HOLDOUT, _table(300, 3).assign(x_z=np.nan), INFO, "c")
    json.dumps(empty, allow_nan=False)
    assert empty["fidelity"]["column_distance"]["x_z"] is None


def test_a_label_that_does_not_exist_is_not_rounded():
    out = ev.evaluate(TRAIN, HOLDOUT, _table(300, 3).assign(g_l=0.5), INFO)
    assert out["fidelity"]["column_distance"]["g_l"] == 1


def test_a_holdout_class_that_the_synthetic_table_does_not_have():
    syn = _table(800, 2)
    out = ev.evaluate(TRAIN, HOLDOUT, syn[syn.g_l != 2], INFO, "g")["utility"]
    assert out["tstr"]["roc_auc_macro"] is None and out["tstr"]["roc_auc_reason"]
    assert out["trtr"]["roc_auc_macro"] > 0.5


def test_wrong_input_is_an_error():
    with pytest.raises(ValueError, match="holdout"):
        ev.evaluate(TRAIN, HOLDOUT[["x_z"]], TRAIN, INFO)
    with pytest.raises(ValueError, match="STG_EVAL_TARGET"):
        ev.evaluate(TRAIN, HOLDOUT, TRAIN, INFO, "nope")


def _with_rare_labels(rows, seed, share=0.03):
    """One label with 97% of the rows, and one rare label."""
    return _table(rows, seed).assign(g_l=(np.random.default_rng(seed + 50).random(rows) < share).astype(int))


def test_rare_labels_that_disappear_are_found():
    train, holdout = _with_rare_labels(2000, 0), _with_rare_labels(1000, 1)
    good, half, bad = (ev.evaluate(train, holdout, t, INFO)["rare_labels"] for t in (
        _with_rare_labels(2000, 2), _with_rare_labels(2000, 2, 0.015), _table(2000, 2).assign(g_l=0)))
    assert good["rare_labels"] == bad["rare_labels"] == 1
    assert 0.7 < good["kept_share"] <= 1 and good["lost_labels"] == 0
    assert half["kept_share"] == pytest.approx(0.5, abs=0.2) and half["lost_labels"] == 0
    assert bad["kept_share"] == 0 and bad["lost_labels"] == 1
    assert bad["kept_share_holdout"] > 0.6   # the reference: other real rows
    assert good["labels_with_enough_rows"] == 4   # 2 labels of g and 2 of c


def test_too_many_of_one_rare_label_do_not_hide_a_lost_one():
    rng = np.random.default_rng(0)
    train = _table(4000, 0).assign(g_l=rng.choice(3, 4000, p=[0.94, 0.03, 0.03]))
    syn = _table(4000, 1).assign(g_l=rng.choice([0, 1], 4000, p=[0.8, 0.2]))   # no label 2, and too many of 1
    out = ev.evaluate(train, HOLDOUT, syn, INFO)["rare_labels"]
    assert out["kept_share"] == pytest.approx(0.5, abs=0.1) and out["lost_labels"] == 1


def test_a_table_without_rare_labels_has_no_kept_share():
    out = ev.evaluate(TRAIN, HOLDOUT, _table(300, 3), INFO)["rare_labels"]
    assert out["rare_labels"] == 0 and out["kept_share"] is None and out["kept_share_holdout"] is None
    assert out["lost_labels"] == 0


def test_the_rare_labels_do_not_show_a_label():
    """A rare label can identify a person."""
    train = _with_rare_labels(2000, 0).replace({"g_l": {1: 7345}})
    out = ev.evaluate(train, train.iloc[:500], train.assign(g_l=0), INFO)["rare_labels"]
    assert "7345" not in json.dumps(out)
