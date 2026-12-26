"""The seed of TabSyn must reach the training and the sampling, which run in subprocesses."""
import os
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
        for folder in model._cleanup_dirs:
            path = os.path.join(folder, "model.pt")
            if os.path.exists(path):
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
