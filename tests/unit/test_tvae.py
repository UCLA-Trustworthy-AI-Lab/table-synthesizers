import pytest
import pandas as pd
import numpy as np
import torch
from stg.TVAE.TVAE import TVAE

pytestmark = pytest.mark.gpu

def test_tvae_initialization():
    model = TVAE(epochs=1)
    assert model._epochs == 1

def test_tvae_fit_and_sample(sample_data):
    model = TVAE(epochs=1, batch_size=10)
    model.fit(sample_data)
    
    samples = model.sample(10, return_dataframe=True)
    
    assert len(samples) == 10
    assert samples.shape[1] == sample_data.shape[1]


def test_tvae_reports_step_and_epoch_metrics(sample_data):
    """#60 step 3: each batch and each epoch go to the attached recorder."""
    from stg.run_metrics import Recorder
    rec = Recorder()
    model = TVAE(epochs=2, batch_size=10)
    model.set_recorder(rec)
    model.fit(sample_data)
    steps = [r for r in rec.train if "step" in r]
    epochs = [r for r in rec.train if "step" not in r]
    assert steps, "no step rows"
    for key in ("loss", "loss_reconstruction", "loss_kl", "grad_norm", "lr"):
        assert key in steps[0], key
    assert steps[0]["grad_norm"] is not None
    assert rec.progress()[1] == 100 * 2
    assert [r["epoch"] for r in epochs] == [1, 2]
    for key in ("loss", "weight_norm", "epoch_time_s"):
        assert key in epochs[0], key
