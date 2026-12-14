import pytest
import sys
import os
import pandas as pd
import numpy as np

# Add src to the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../src')))

from stg.tableSynthesizer import TableSynthesizer

pytestmark = pytest.mark.synthcity

# Check if GREAT is available
try:
    from stg.tableSynthesizer import DEFAULT_MODELS
    GREAT_AVAILABLE = 'GREAT' in DEFAULT_MODELS
except ImportError:
    GREAT_AVAILABLE = False


def create_test_dataframe():
    """Create a test DataFrame"""
    np.random.seed(42)  # For reproducible tests
    
    df = pd.DataFrame({
        'numeric_col1': np.random.randn(50),
        'numeric_col2': np.random.uniform(0, 1, 50),
        'categorical_col': np.random.choice(['A', 'B', 'C'], 50),
        'binary_col': np.random.choice([0, 1], 50)
    })
    
    return df


@pytest.mark.skipif(not GREAT_AVAILABLE, reason="GREAT not available due to missing dependencies")
def test_GREAT_initialization():
    """Test GREAT model initialization"""
    config = {}
    synthesizer = TableSynthesizer('GREAT', config)
    assert synthesizer.model is not None
    print("GREAT model initialized successfully")


@pytest.mark.skipif(not GREAT_AVAILABLE, reason="GREAT not available due to missing dependencies")
def test_GREAT_dataframe_support(tmp_path):
    """Test GREAT with DataFrame input"""
    # Create test DataFrame
    df = create_test_dataframe()

    # n_iter=20 is about the least training that gives parseable rows: with
    # fewer epochs GREAT returns fewer rows than asked, or sampling retries for
    # a long time. Checkpoints go to tmp_path, not into the checkout.
    config = {"n_iter": 20, "experiment_dir": str(tmp_path)}

    # Initialize synthesizer
    synthesizer = TableSynthesizer('GREAT', config)
    
    # Test fitting with DataFrame (GREAT only supports DataFrame)
    synthesizer.fit(df)
    
    # Test tensor output
    n_samples = 20
    sampled_tensor = synthesizer.sample(n=n_samples)
    assert sampled_tensor.shape[0] == n_samples, f"Expected {n_samples} samples, got {sampled_tensor.shape[0]}"
    assert sampled_tensor.shape[1] == df.shape[1], f"Expected {df.shape[1]} features, got {sampled_tensor.shape[1]}"
    
    # Test DataFrame output
    sampled_df = synthesizer.sample(n=n_samples, return_dataframe=True)
    assert sampled_df.shape[0] == n_samples, f"Expected {n_samples} samples, got {sampled_df.shape[0]}"
    assert isinstance(sampled_df, pd.DataFrame), f"Expected pd.DataFrame, got {type(sampled_df)}"
    
    # Check column names match
    expected_cols = set(df.columns)
    actual_cols = set(sampled_df.columns)
    assert expected_cols == actual_cols, f"Column names mismatch. Expected: {expected_cols}, Got: {actual_cols}"
    
    print("GREAT DataFrame test passed successfully!")


@pytest.mark.skipif(not GREAT_AVAILABLE, reason="GREAT not available due to missing dependencies")
def test_GREAT_different_data_types(tmp_path):
    """Test GREAT with different data types"""
    np.random.seed(42)
    df = pd.DataFrame({
        'int_col': np.random.randint(0, 100, 40),
        'float_col': np.random.randn(40),
        'category_col': np.random.choice(['X', 'Y', 'Z'], 40),
        'binary_col': np.random.choice(['Yes', 'No'], 40)
    })

    # See test_GREAT_dataframe_support for n_iter=20.
    config = {"n_iter": 20, "experiment_dir": str(tmp_path)}
    synthesizer = TableSynthesizer('GREAT', config)
    synthesizer.fit(df)
    
    synthetic_df = synthesizer.sample(n=15, return_dataframe=True)
    
    # Verify output
    assert synthetic_df.shape[0] == 15
    assert synthetic_df.shape[1] == 4
    assert all(col in synthetic_df.columns for col in df.columns)
    
    print("GREAT different data types test passed!")


def test_GREAT_availability():
    """Test if GREAT is properly detected as available or not"""
    if GREAT_AVAILABLE:
        print("GREAT is available and registered in DEFAULT_MODELS")
    else:
        print("GREAT is not available due to missing synthcity dependencies (expected)")
        pytest.skip("GREAT not available due to missing dependencies")


if __name__ == "__main__":
    test_GREAT_availability()
    if GREAT_AVAILABLE:
        test_GREAT_initialization()
        test_GREAT_dataframe_support() 
        test_GREAT_different_data_types()