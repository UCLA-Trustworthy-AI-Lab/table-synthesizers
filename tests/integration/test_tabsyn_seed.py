"""The seed of TabSyn must reach the training and the sampling, which run in subprocesses."""
from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd
import pytest
import torch

from stg.tableSynthesizer import DEFAULT_MODELS, TableSynthesizer

pytestmark = pytest.mark.skipif("TabSyn" not in DEFAULT_MODELS, reason="TabSyn is not installed")


def _run(**seed):
    """Train a small model. Return the weights of the VAE and the diffusion model, and two samples."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=200), "label": rng.choice(["a", "b"], 200), "y": rng.normal(size=200)})
    model = TableSynthesizer("TabSyn", {"epochs": 3, **seed}).model
    try:
        model.train(df)
        weights = []
        for path in sorted(Path(model._run_dir).rglob("model.pt")):
            state = torch.load(path, map_location="cpu")
            weights.append(torch.cat([v.flatten().float() for v in state.values()]))
        assert len(weights) == 2  # the VAE and the diffusion model
        samples = [model.sample(20, return_dataframe=True) for _ in range(2)]
    finally:
        model.cleanup()
    return weights, samples


_first_run = lru_cache(maxsize=None)(_run)


def _same_weights(a, b):
    return [torch.equal(x, y) for x, y in zip(a, b)]


def test_the_same_seed_gives_the_same_model_and_samples():
    (weights_a, samples_a), (weights_b, samples_b) = _first_run(seed=1), _run(seed=1)
    assert _same_weights(weights_a, weights_b) == [True, True]
    pd.testing.assert_frame_equal(samples_a[0], samples_b[0])


@pytest.mark.parametrize("other", [{"seed": 2}, {"random_state": 2}])
def test_a_different_seed_gives_a_different_model_and_samples(other):
    (weights_a, samples_a), (weights_b, samples_b) = _first_run(seed=1), _first_run(**other)
    assert _same_weights(weights_a, weights_b) == [False, False]
    assert not samples_a[0].equals(samples_b[0])


def test_random_state_is_the_same_as_seed():
    (weights_a, samples_a), (weights_b, samples_b) = _first_run(seed=2), _first_run(random_state=2)
    assert _same_weights(weights_a, weights_b) == [True, True]
    pd.testing.assert_frame_equal(samples_a[0], samples_b[0])


def test_no_seed_is_the_same_as_seed_0():
    (weights_a, samples_a), (weights_b, samples_b) = _first_run(), _first_run(seed=0)
    assert _same_weights(weights_a, weights_b) == [True, True]
    pd.testing.assert_frame_equal(samples_a[0], samples_b[0])


def test_a_second_sample_call_gives_the_same_rows():
    _, (first, second) = _first_run(seed=1)
    pd.testing.assert_frame_equal(first, second)


def test_no_row_is_a_repeat_of_another_row():
    """TabSyn trains on 90% of the table, made that number of rows, and repeated them to get more."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=60), "label": rng.choice(["a", "b"], 60), "y": rng.normal(size=60)})
    model = TableSynthesizer("TabSyn", {"epochs": 3, "seed": 1}).model
    try:
        model.train(df)
        few, many = (model.sample(n, return_dataframe=True) for n in (60, 250))
    finally:
        model.cleanup()
    assert len(few) == 60 and len(many) == 250
    assert not few.duplicated().any() and not many.duplicated().any()
    pd.testing.assert_frame_equal(many.head(54), few.head(54))   # the first batch is always the same


# ---- save and load ----

def _table(rows=211):
    rng = np.random.default_rng(0)
    return pd.DataFrame({"x": rng.normal(size=rows), "label": rng.choice(["a", "b"], rows), "y": rng.normal(size=rows)})


@pytest.fixture(scope="module")
def trained():
    with TableSynthesizer("TabSyn", {"epochs": 3, "seed": 1}).model as model:
        model.train(_table())
        yield model


def test_a_saved_model_gives_the_same_samples_without_the_files_of_the_training(trained, tmp_path):
    torch.save(trained.get_state(), tmp_path / "model.pt")
    with TableSynthesizer("TabSyn", {"epochs": 3}).model as loaded:
        loaded.load_state(tmp_path / "model.pt")
        loaded.set_seed(1)   # the file holds no seed
        pd.testing.assert_frame_equal(loaded.sample(20, return_dataframe=True), trained.sample(20, return_dataframe=True))
        loaded.set_seed(2)
        assert not loaded.sample(20, return_dataframe=True).equals(trained.sample(20, return_dataframe=True))


def test_the_saved_files_hold_no_training_rows(trained):
    files = trained.get_state()["files"]
    assert set(files) == {"info.json", "decoder.pt", "model.pt", "sampling.pkl"}   # and not train_z.npy or a table
    values = {repr(v) for v in _table()["x"]}
    for name, part in files.items():
        content = part.numpy().tobytes()
        assert not any(v.encode() in content for v in values), name
        for dtype in (np.float32, np.float64):
            rows = _table()[["x", "y"]].to_numpy(dtype)[:50]
            assert not any(row.tobytes() in content for row in rows), name


def test_a_model_without_its_files_cannot_be_saved():
    model = TableSynthesizer("TabSyn", {"epochs": 3}).model
    model.train(_table())
    model.cleanup()
    with pytest.raises(RuntimeError, match="no trained weights"):
        model.get_state()


@pytest.mark.parametrize("epochs", [None, 1])
def test_a_model_that_did_not_train_keeps_its_state(epochs, caplog):
    """With one epoch, the samples are copies of rows. The file must hold them, and the save says it."""
    model, loaded = (TableSynthesizer("TabSyn", {"epochs": 1}).model for _ in range(2))
    if epochs:
        model.train(_table())
    loaded.load_state(model.get_state())
    assert loaded.trained is bool(epochs)
    assert len([r for r in caplog.records if "Do not share" in r.message]) == bool(epochs)
    if epochs:
        assert loaded.sample(5, return_dataframe=True).shape == (5, 3)
