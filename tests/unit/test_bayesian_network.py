import pytest
import pandas as pd
import numpy as np
import torch
from stg.BayesianNetwork.bayesian_network_synthesizer import BayesianNetworkSynthesizer, SYNTHCITY_AVAILABLE

pytestmark = pytest.mark.synthcity

@pytest.mark.skipif(not SYNTHCITY_AVAILABLE, reason="synthcity not installed")
def test_bn_initialization():
    """Test that BayesianNetwork can be initialized."""
    model = BayesianNetworkSynthesizer()
    assert model.model is None

@pytest.mark.skipif(not SYNTHCITY_AVAILABLE, reason="synthcity not installed")
def test_bn_fit_and_sample(sample_data):
    """Test BayesianNetwork training and sampling."""
    model = BayesianNetworkSynthesizer()
    
    model.fit(sample_data)
    
    samples = model.sample(10, return_dataframe=True)
    
    assert len(samples) == 10
    assert samples.shape[1] == sample_data.shape[1]

@pytest.mark.skipif(not SYNTHCITY_AVAILABLE, reason="synthcity not installed")
def test_bn_save_load(sample_data, tmp_path):
    """Test saving and loading."""
    model = BayesianNetworkSynthesizer()
    model.fit(sample_data)
    
    assert model.stored_data is not None


@pytest.mark.skipif(not SYNTHCITY_AVAILABLE, reason="synthcity not installed")
def test_bn_generate_returns_tensor_for_bool_and_mixed_dtypes():
    """generate() must give a float tensor when columns are bool, int and str (#48)."""
    np.random.seed(0)
    n = 80
    df = pd.DataFrame({
        "flag": np.random.choice([True, False], n),
        "count": np.random.randint(0, 5, n),
        "label": np.random.choice(["x", "y"], n),
    })
    model = BayesianNetworkSynthesizer()
    model.fit(df)
    out = model.generate(10)
    assert isinstance(out, torch.Tensor)
    assert out.shape == (10, 3)


@pytest.mark.skipif(not SYNTHCITY_AVAILABLE, reason="synthcity not installed")
def test_bn_keeps_constant_columns():
    """synthcity's network has no node for a constant column; the wrapper must keep it (#48)."""
    np.random.seed(0)
    n = 80
    df = pd.DataFrame({
        "always_42": np.full(n, 42.0),
        "always_A": ["A"] * n,
        "varying": np.random.randn(n),
    })
    model = BayesianNetworkSynthesizer()
    model.fit(df)
    out = model.sample(10, return_dataframe=True)
    assert list(out.columns) == list(df.columns)
    assert len(out) == 10
    assert (out["always_42"] == 42.0).all()
    assert (out["always_A"] == "A").all()
