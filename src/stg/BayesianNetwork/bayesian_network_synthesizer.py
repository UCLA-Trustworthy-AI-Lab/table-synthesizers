import numpy as np
import pandas as pd
import torch
from typing import Optional

from ..base import BaseSynthesizer
from ..synthcity_rows import forget_rows
from ..table_facts import TableFacts

try:
    from synthcity.plugins import Plugins
    from synthcity.plugins.core.dataloader import GenericDataLoader
    # pgmpy 1.0.0 introduced too many breaking changes for the synthcity version
    # we depend on (K2Score→K2, BicScore→BIC, BayesianNetwork→DiscreteBayesianNetwork,
    # etc.). Pin pgmpy<1.0.0 in the Docker image; mark unavailable otherwise so
    # tests gracefully skip instead of erroring.
    import pgmpy as _pgmpy_check
    _pgmpy_major = int(_pgmpy_check.__version__.split('.')[0])
    if _pgmpy_major >= 1:
        raise ImportError(
            f"pgmpy {_pgmpy_check.__version__} is not compatible with this version "
            "of synthcity. BayesianNetwork requires pgmpy<1.0.0. "
            "Rebuild the Docker image with the pinned version."
        )
    SYNTHCITY_AVAILABLE = True
except (ImportError, AttributeError, ValueError):
    SYNTHCITY_AVAILABLE = False


_ROWS_PER_VALUE = 10   # a value with fewer rows can show one row


class BayesianNetworkSynthesizer(BaseSynthesizer):
    """
    Bayesian Network-based synthesizer for tabular data generation.

    This synthesizer uses synthcity's Bayesian Network implementation to learn
    conditional dependencies between columns and generate synthetic data.
    Only supports DataFrame input (not DataLoader).

    Synthcity plugin parameters (passed via config dict):
        struct_learning_n_iter (int): Structure learning iterations. Default: 1000.
        struct_learning_search_method (str): DAG search method.
            Options: "hillclimb", "pc", "tree_search". Default: "tree_search".
        struct_learning_score (str): Structure scoring metric.
            Options: "bdeu", "bds", "bic", "k2". Default: "k2".
        struct_max_indegree (int): Max parent nodes per variable. Default: 4.
        encoder_max_clusters (int): Encoding clusters for discretization. Default: 10.
        encoder_noise_scale (float): Noise added to prevent data leakage. Default: 0.1.
        random_state (int): Random seed. Default: 0.
        sampling_patience (int): Max retries for schema-valid sampling. Default: 500.
    """

    # Parameters that synthcity's BayesianNetwork plugin accepts
    _SYNTHCITY_PARAMS = {
        'struct_learning_n_iter', 'struct_learning_search_method',
        'struct_learning_score', 'struct_max_indegree',
        'encoder_max_clusters', 'encoder_noise_scale',
        'random_state', 'sampling_patience',
    }

    def __init__(self, data_info=None, **kwargs):
        if not SYNTHCITY_AVAILABLE:
            raise ImportError("synthcity package is required for BayesianNetworkSynthesizer. "
                            "Install it with: pip install synthcity")

        # Extract synthcity-specific params before passing to base class
        self._synthcity_kwargs = {}
        for key in list(kwargs.keys()):
            if key in self._SYNTHCITY_PARAMS:
                self._synthcity_kwargs[key] = kwargs.pop(key)

        super().__init__(data_info=data_info, **kwargs)
        self.model = None
        self._table = None   # the TableFacts
        self._constant_columns = {}

    def fit(self, data):
        """Sklearn-style fit method."""
        self.train(data)

    def train(self, train_data, batch_size=32):
        """Override base train method to handle DataFrame input directly."""
        import logging
        logger = logging.getLogger(__name__)

        if not isinstance(train_data, pd.DataFrame):
            raise ValueError("BayesianNetworkSynthesizer only supports DataFrame input, not DataLoader")

        # Skip base class conversion and handle DataFrame directly
        self.start_threading()

        # Build synthcity plugin kwargs
        plugin_kwargs = dict(self._synthcity_kwargs)

        if plugin_kwargs:
            logger.info("BayesianNetwork: using plugin params: %s", plugin_kwargs)

        # synthcity learns the network from the edges between columns. A
        # constant column gets no edge, so the network has no node for it and
        # sampling fails with a KeyError. Keep each constant value here, train
        # on the other columns, and add the constants back in _generate.
        self._constant_columns = {
            col: train_data[col].iloc[0]
            for col in train_data.columns
            if train_data[col].nunique(dropna=False) <= 1
        }
        varying = train_data.drop(columns=list(self._constant_columns))
        if varying.shape[1] == 0:
            raise ValueError("BayesianNetworkSynthesizer needs at least one column that is not constant")

        # Create synthcity loader and train model
        loader = GenericDataLoader(varying)
        self.model = Plugins().get("bayesian_network", **plugin_kwargs)
        self.model.fit(loader)

        self._forget_table(train_data)
        logger.info("BayesianNetwork: trained on %d samples", self._table.n_rows)

        self.stop_threading()
    
    def _forget_table(self, table):
        self._table = TableFacts(table)
        self._rare_values = [col for col in table.columns if table[col].value_counts().min() < _ROWS_PER_VALUE]
        forget_rows(self.model)

    def _rows_in_saved_model(self):
        if self.__dict__.get("_rare_values"):
            return ("values of real training rows, because the network has one state for each different value "
                    f"of the columns {self._rare_values}")

    def _train(self, train_data):
        """Not used - we override train() directly."""
        pass
    
    def _generate(self, n_samples):
        """Generate synthetic samples using Bayesian Network."""
        if self.model is None:
            raise RuntimeError("Model must be trained before generating samples")
        
        # Generate samples using synthcity
        synthetic_loader = self.model.generate(count=n_samples)
        synthetic_df = synthetic_loader.dataframe()

        if self._constant_columns:
            for col, value in self._constant_columns.items():
                synthetic_df[col] = pd.Series(
                    [value] * len(synthetic_df),
                    index=synthetic_df.index,
                    dtype=self._table.dtypes[col],
                )
            synthetic_df = synthetic_df[self._table.columns]

        return synthetic_df
    
    def sample(self, n=None, return_dataframe=False):
        """Generate synthetic samples."""
        if n is None:
            n = self._table.n_rows if self._table is not None else 100
        
        synthetic_df = self._generate(n)
        
        if return_dataframe:
            return synthetic_df
        else:
            # Convert to tensor format for compatibility
            # First encode categorical columns if any
            encoded_df = self._encode_for_tensor(synthetic_df)
            return torch.tensor(encoded_df.values, dtype=torch.float32)
    
    def _encode_for_tensor(self, df):
        """Encode DataFrame for tensor conversion.

        Normalises every column to float64 so that df.values returns a
        homogeneous numpy array that torch can consume.  In pandas 2.0+ a
        DataFrame with mixed numeric dtypes (bool + int64 + float64) can
        return an object-dtype array from .values, which torch rejects.
        This is the same encoding as the ARF and NFlow wrappers.

        Rules applied per column:
          - pd.Categorical → cast to object first (avoids code-vs-label mismatch)
          - non-numeric (object/string/bool-object) → label-encode → float64
          - numeric (bool, int*, float*) → cast to float64 directly
        """
        encoded_df = df.copy()

        for col in df.columns:
            series = encoded_df[col]
            if isinstance(series.dtype, pd.CategoricalDtype):
                encoded_df[col] = series.astype(object)
                series = encoded_df[col]
            if not pd.api.types.is_numeric_dtype(series):
                encoded_df[col] = self._table.codes(series, col).astype(np.float64)
            else:
                encoded_df[col] = series.astype(np.float64)

        return encoded_df

    def generate(self, n_samples, condition=None):
        """Generate synthetic samples - called by TableSynthesizer.sample()."""
        # Generate decoded synthetic data (with original types)
        synthetic_decoded_df = self._generate(n_samples)
        
        # Create encoded version for tensor compatibility
        synthetic_encoded_df = self._encode_for_tensor(synthetic_decoded_df)
        
        # Store both versions
        self._last_generated_encoded_df = synthetic_encoded_df
        self._last_generated_df = synthetic_decoded_df
        
        # Convert encoded version to tensor for TableSynthesizer compatibility
        return torch.tensor(synthetic_encoded_df.values, dtype=torch.float32)
    
    def decode_samples(self, tensor_samples):
        """Convert tensor samples back to DataFrame - used for return_dataframe=True."""
        # Return the stored DataFrame if available and matches size
        if hasattr(self, '_last_generated_df') and self._last_generated_df.shape[0] == tensor_samples.shape[0]:
            return self._last_generated_df
        else:
            # Fallback: reconstruct DataFrame from tensor (loses original dtypes)
            if self._table is not None:
                columns = self._table.columns
                return pd.DataFrame(tensor_samples.numpy(), columns=columns)
            else:
                return pd.DataFrame(tensor_samples.numpy())