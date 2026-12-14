import pytest
import pandas as pd
import numpy as np
import torch
from stg.GREAT.great_synthesizer import GREATSynthesizer, SYNTHCITY_AVAILABLE

pytestmark = pytest.mark.synthcity

@pytest.mark.skipif(not SYNTHCITY_AVAILABLE, reason="synthcity not installed")
def test_great_initialization():
    model = GREATSynthesizer()
    assert model.model is None

@pytest.mark.skipif(not SYNTHCITY_AVAILABLE, reason="synthcity not installed")
def test_great_fit_and_sample(sample_data, tmp_path):
    # The default n_iter=100 takes about 30 minutes on a 4-CPU CI runner;
    # 20 is about the least that gives parseable rows.
    model = GREATSynthesizer(n_iter=20, experiment_dir=str(tmp_path))
    model.fit(sample_data)
    samples = model.sample(10, return_dataframe=True)
    assert len(samples) == 10
    assert samples.shape[1] == sample_data.shape[1]


@pytest.mark.skipif(not SYNTHCITY_AVAILABLE, reason="synthcity not installed")
def test_great_accepts_torch_device_from_synthcity():
    """synthcity gives be_great a torch.device; be_great>=0.0.14 calls .startswith on it (#47)."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    from be_great.great import GReaT

    GREATSynthesizer()  # applies the be_great patches
    fake = SimpleNamespace(device=None, model=MagicMock())
    resolved = GReaT._resolve_device(fake, torch.device("cpu"))
    assert resolved == torch.device("cpu")
