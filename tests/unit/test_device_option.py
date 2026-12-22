"""The device option of a model must survive fit() (#102).

Each test makes torch report a GPU, so it shows the device choice on any
machine. The tests replace _train() with a no-op: they check the device
that fit() selects, not the training.
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from stg.PATECTGAN.patectgan import PATECTGAN
from stg.TabDDPM.tabddpm import TabDDPM
from stg.TVAE.TVAE import TVAE
from stg.identity.identity import Identity

pytestmark = pytest.mark.gpu


@pytest.fixture
def gpu_reported(monkeypatch):
    """Make torch report one CUDA device, so auto-detection picks CUDA."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i=0: "fake GPU")
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda i=0: SimpleNamespace(total_memory=8 * 1024**3))


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    return pd.DataFrame({"x": rng.normal(size=40), "y": rng.integers(0, 3, 40).astype(str)})


def _fit_without_training(model, data):
    model._train = lambda train_data: None
    model.fit(data)
    return model.device


@pytest.mark.parametrize("make", [
    lambda: PATECTGAN(epochs=1, batch_size=10, cuda=False),
    lambda: TVAE(epochs=1, batch_size=10, cuda=False),
    lambda: TabDDPM(steps=1, cuda=False),
], ids=["PATECTGAN", "TVAE", "TabDDPM"])
def test_cuda_false_trains_on_the_cpu_when_a_gpu_is_present(gpu_reported, data, make):
    assert _fit_without_training(make(), data).type == "cpu"


def test_a_model_with_no_device_option_still_auto_detects(gpu_reported, data):
    assert _fit_without_training(Identity(), data).type == "cuda"
