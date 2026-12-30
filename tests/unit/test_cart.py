import pickle

import pytest
import pandas as pd
import numpy as np
import torch
from stg.CART.cart_synthesizer import CARTSynthesizer

def test_cart_initialization():
    """Test that CART can be initialized."""
    model = CARTSynthesizer()
    with pytest.raises(RuntimeError, match="trained"):
        model.sample(5)

def test_cart_fit_and_sample(sample_data):
    """Test CART training and sampling."""
    model = CARTSynthesizer(max_depth=5)
    
    model.fit(sample_data)
    
    samples = model.sample(10, return_dataframe=True)
    
    assert len(samples) == 10
    assert samples.shape[1] == sample_data.shape[1]

def test_cart_save_load(sample_data):
    """A loaded model gives the same samples."""
    model = CARTSynthesizer(random_state=0)
    model.fit(sample_data)
    loaded_model = pickle.loads(pickle.dumps(model))
    pd.testing.assert_frame_equal(loaded_model.sample(10, return_dataframe=True),
                                  model.sample(10, return_dataframe=True))


# --- Copied rows ---

def _table(rows=900):
    rng = np.random.default_rng(0)
    return pd.DataFrame({"a": rng.normal(size=rows), "b": rng.normal(size=rows),
                         "text": rng.choice(["u", "v", "w"], rows), "c": rng.normal(size=rows)})


def _copy_rate(model, table):
    rows = set(table.itertuples(index=False, name=None))
    samples = model.sample(1000, return_dataframe=True)
    return np.mean([row in rows for row in samples.itertuples(index=False, name=None)])


def _copy_warnings(caplog):
    return [r.levelname for r in caplog.records if "copies of real training rows" in r.message]


@pytest.mark.parametrize("config", [{}, {"max_depth": 20}])
def test_cart_samples_are_not_copies_of_the_training_rows(config, caplog):
    table = _table()
    model = CARTSynthesizer(random_state=0, **config)
    model.fit(table)
    assert _copy_rate(model, table) < 0.02
    assert _copy_warnings(caplog) == []


def test_cart_uses_min_samples_leaf_and_warns_if_it_is_small(caplog):
    table = _table()
    model = CARTSynthesizer(random_state=0, min_samples_leaf=1)
    model.fit(table)
    assert _copy_rate(model, table) == 1.0
    assert _copy_warnings(caplog) == ["WARNING"]


def _easy_to_copy(rows, seed=0):
    """As in the Titanic table: one number identifies the row, and only one other column is free.

    CART gives a real row back if it takes the correct "age" from the leaf.
    """
    rng = np.random.default_rng(seed)
    fare = rng.normal(size=rows)
    return pd.DataFrame({"fare": fare, "pclass": np.digitize(fare, [-0.5, 0.5]), "age": rng.integers(1, 80, rows),
                         "deck": np.where(fare > 0, "A", "B")})


@pytest.mark.parametrize("seed", range(3))
def test_cart_makes_few_copies_of_a_table_that_is_easy_to_copy(seed):
    table = _easy_to_copy(900, seed)
    model = CARTSynthesizer(random_state=seed)
    model.fit(table)
    assert _copy_rate(model, table) < 0.06   # it was about 0.1 with 10 rows in each leaf


@pytest.mark.parametrize("rows, leaf", [(50, 10), (200, 10), (400, 20), (600, 30), (5000, 30)])
def test_cart_default_leaf_grows_with_the_table(rows, leaf):
    model = CARTSynthesizer(random_state=0)
    model.fit(_table(rows))
    sizes = [tree.tree_.n_node_samples[tree.tree_.children_left == -1].min() for tree in model._trees["trees"].values()]
    assert min(sizes) >= leaf
    assert rows < 100 or min(sizes) < 2 * leaf


def test_cart_warns_if_many_samples_are_copies(caplog):
    CARTSynthesizer(random_state=0).fit(_easy_to_copy(200))
    messages = [r.getMessage() for r in caplog.records if "copies of real training rows" in r.message]
    assert len(messages) == 1 and "%" in messages[0]


def test_cart_check_for_copies_does_not_change_the_random_numbers():
    import random
    np.random.seed(5)
    random.seed(5)
    expected = np.random.rand(), random.random()
    np.random.seed(5)
    random.seed(5)
    CARTSynthesizer(random_state=0).fit(_table())
    assert (np.random.rand(), random.random()) == expected


def test_cart_warns_that_a_table_of_one_column_gives_copies(caplog):
    CARTSynthesizer().fit(_table()[["a"]])
    assert _copy_warnings(caplog) == ["WARNING"]


def test_cart_tensor_sample_uses_the_labels_of_the_training():
    """A sample without the first label must not change the codes, or the labels of later samples."""
    table = pd.DataFrame({"x": np.arange(300.0), "text": ["a"] + ["b"] * 150 + ["c"] * 149})
    model = CARTSynthesizer(random_state=0)
    model.fit(table)
    before = model.sample(20, return_dataframe=True)
    assert set(before["text"]) == {"b", "c"}
    codes = model.sample(20)[:, 1].tolist()
    assert codes == before["text"].map({"a": 0, "b": 1, "c": 2}).tolist()
    pd.testing.assert_frame_equal(model.sample(20, return_dataframe=True), before)


@pytest.mark.parametrize("value", [0, -1, 0.5, "10", True])
def test_cart_refuses_a_min_samples_leaf_that_is_not_a_whole_number(value):
    with pytest.raises(ValueError, match="min_samples_leaf"):
        CARTSynthesizer(min_samples_leaf=value)


# --- Saved models ---

def _objects(value, seen=None):
    """Each object that a pickle of the value would hold."""
    seen = {} if seen is None else seen
    if id(value) in seen:
        return seen
    seen[id(value)] = value
    if isinstance(value, dict):
        children = list(value.values())
    elif isinstance(value, (list, tuple, set)):
        children = list(value)
    else:
        children = list(getattr(value, "__dict__", {}).values())
    for child in children:
        _objects(child, seen)
    return seen


def test_cart_saved_model_does_not_contain_the_training_table():
    table = _table()
    model = CARTSynthesizer(random_state=0)
    model.fit(table)
    model.generate(500)   # the last samples can be copies of rows, so they must not be in the file
    objects = list(_objects(pickle.loads(pickle.dumps(model))).values())
    assert not any(isinstance(v, (pd.DataFrame, pd.Series)) for v in objects)
    # Values in the order of the rows would let a person build the rows again.
    values = [v for v in objects if isinstance(v, np.ndarray) and len(v) > 1]
    assert sum(len(v) for v in values) >= 3 * len(table)   # the check found the values of a, b and c
    assert all((np.diff(v) >= 0).all() for v in values)


def test_cart_second_fit_replaces_the_first():
    model = CARTSynthesizer(random_state=0)
    model.fit(_table())
    second = _table(300)[["b", "text"]]
    model.fit(second)
    assert model.sample(return_dataframe=True).shape == second.shape
    assert model.numeric_cols == ["b"] and model.categorical_cols == ["text"]


def _old_state(table):
    """The state in a pickle of an earlier version: with the table, and without trees."""
    fitted = CARTSynthesizer(random_state=0)
    fitted.fit(table)
    state = CARTSynthesizer(random_state=0).__dict__
    state.pop("min_samples_leaf")
    state.pop("_trees", None)
    state.update(original_data=table.copy(), trained_data=fitted._encode_categorical_data(table),
                 categorical_encoders=fitted.categorical_encoders,
                 numeric_cols=["a", "b", "c"], categorical_cols=["text"],
                 _last_generated_df=table.sample(500, random_state=0),   # its samples were copies
                 _last_generated_encoded_df=fitted._encode_categorical_data(table.sample(500, random_state=0)))
    return state


def test_cart_model_of_an_earlier_version_loads_without_the_table(caplog):
    table = _table()
    state = _old_state(table)
    caplog.clear()
    model = CARTSynthesizer.__new__(CARTSynthesizer)
    model.__setstate__(state)   # as pickle does it
    assert not any(isinstance(v, pd.DataFrame) for v in _objects(model).values())
    assert _copy_rate(model, table) < 0.02
    assert [r.levelname for r in caplog.records if "full training table" in r.message] == ["WARNING"]


def _id_warnings(caplog, **columns):
    table = _table(200).assign(**columns)
    caplog.clear()
    CARTSynthesizer(random_state=0).fit(table)
    return [r.getMessage() for r in caplog.records if "ID" in r.getMessage()]


NAMES = [f"visitor {i}" for i in range(200)]


@pytest.mark.parametrize("values", [
    np.arange(200) + 5550000, (np.arange(200) + 5550000).astype(float), pd.array(range(200), dtype="Int64"),
    NAMES, pd.Categorical(NAMES), NAMES[:195] + ["visitor 0"] * 5, NAMES[:60] + [None] * 140,
], ids=["whole numbers", "whole numbers as float", "Int64", "names", "category", "some repeated", "some missing"])
def test_cart_warns_about_a_column_that_looks_like_an_id(values, caplog):
    messages = _id_warnings(caplog, contact=values)
    assert len(messages) == 1 and "'contact'" in messages[0]
    assert "555" not in messages[0] and "visitor" not in messages[0]   # a log must not show the values


def test_cart_names_all_id_columns_in_one_warning(caplog):
    messages = _id_warnings(caplog, contact=NAMES, number=np.arange(200))
    assert len(messages) == 1 and "'contact', 'number'" in messages[0]


@pytest.mark.parametrize("values", [
    np.linspace(0, 1, 200), np.arange(200) % 80, NAMES[:100] * 2, [None] * 190 + NAMES[:10], [None] * 200,
    np.arange(200) % 2 == 0,
], ids=["decimals", "ages", "each name twice", "few values", "only missing", "flags"])
def test_cart_does_not_warn_about_other_columns(values, caplog):
    assert _id_warnings(caplog, contact=values) == []
