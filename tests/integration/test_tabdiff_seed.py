"""The seed of TabDiff must reach the training and the sampling, which run in subprocesses (#110)."""
from functools import lru_cache

import numpy as np
import pandas as pd
import pytest
import torch

from stg.tableSynthesizer import DEFAULT_MODELS, TableSynthesizer

pytestmark = pytest.mark.skipif("TabDiff" not in DEFAULT_MODELS, reason="TabDiff is not installed")


def _run(**seed):
    """Train a small model. Return the start of its weights, and two samples."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=200), "label": rng.choice(["a", "b"], 200), "y": rng.normal(size=200)})
    model = TableSynthesizer("TabDiff", {"epochs": 3, **seed}).model
    checkpoints = []
    run_subprocess = model._run_subprocess

    def keep_checkpoint(args, description, **kwargs):
        if description == "sample":
            state = torch.load(model._in_run_dir(args[args.index("--ckpt_path") + 1]), map_location="cpu")["denoise_fn"]
            checkpoints.append(torch.cat([v.flatten().float() for v in state.values()]))
        return run_subprocess(args, description, **kwargs)

    model._run_subprocess = keep_checkpoint
    try:
        model.train(df)
        samples = [model.sample(20, return_dataframe=True) for _ in range(2)]
    finally:
        model.cleanup()
    return checkpoints[0], samples


_first_run = lru_cache(maxsize=None)(_run)


def test_the_same_seed_gives_the_same_model_and_samples():
    (weights_a, samples_a), (weights_b, samples_b) = _first_run(random_state=1), _run(random_state=1)
    assert torch.equal(weights_a, weights_b)
    pd.testing.assert_frame_equal(samples_a[0], samples_b[0])


@pytest.mark.parametrize("other", [{"random_state": 2}, {"seed": 2}])
def test_a_different_seed_gives_a_different_model_and_samples(other):
    (weights_a, samples_a), (weights_b, samples_b) = _first_run(random_state=1), _first_run(**other)
    assert not torch.equal(weights_a, weights_b)
    assert not samples_a[0].equals(samples_b[0])


def test_no_seed_is_the_same_as_seed_0():
    (weights_a, samples_a), (weights_b, samples_b) = _first_run(), _first_run(random_state=0)
    assert torch.equal(weights_a, weights_b)
    pd.testing.assert_frame_equal(samples_a[0], samples_b[0])


def test_a_second_sample_call_gives_the_same_rows():
    _, (first, second) = _first_run(random_state=1)
    pd.testing.assert_frame_equal(first, second)


def test_a_loaded_model_samples_with_a_new_seed_and_opens_a_file_with_bytes():
    """An earlier version kept the files of the weights as bytes."""
    table = pd.DataFrame({"x": np.linspace(-1, 1, 200), "label": ["a", "b"] * 100, "y": np.linspace(0, 3, 200)})
    with TableSynthesizer("TabDiff", {"epochs": 3, "random_state": 1}).model as trained:
        trained.train(table)
        expected, state = trained.sample(20, return_dataframe=True), trained.get_state()
    state["files"] = {name: part.numpy().tobytes() for name, part in state["files"].items()}
    with TableSynthesizer("TabDiff", {"epochs": 3}).model as loaded:
        loaded.load_state(state)
        loaded.set_seed(1)
        pd.testing.assert_frame_equal(loaded.sample(20, return_dataframe=True), expected)
        loaded.set_seed(2)
        assert not loaded.sample(20, return_dataframe=True).equals(expected)
