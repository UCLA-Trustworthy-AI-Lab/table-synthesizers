import logging
import numbers

import numpy as np
import pandas as pd
import torch
from typing import List, Dict, Optional

from ..base import BaseSynthesizer
from .cart import MIN_SAMPLES_LEAF, copy_rate, default_leaf, fit_cart, id_columns, sample_cart

logger = logging.getLogger(__name__)


class CARTSynthesizer(BaseSynthesizer):
    """
    CART-based synthesizer for tabular data generation.
    
    This synthesizer uses Classification and Regression Trees (CART) to learn
    conditional dependencies between columns and generate synthetic data.
    Only supports DataFrame input (not DataLoader).

    Each value of a sample is a real value from a leaf with at least
    `min_samples_leaf` training rows. The default is 5% of the rows, from 10
    to 30. A small value gives samples that are copies of training rows.
    """

    # Not in a saved model: they are, or can contain, complete training rows
    _NOT_SAVED = ("original_data", "trained_data", "_last_generated_df", "_last_generated_encoded_df")

    # Also for a model that was pickled before this option was available
    min_samples_leaf = None
    
    def __init__(self, data_info=None, max_depth=None, random_state=None,
                 min_samples_leaf=None, **kwargs):
        super().__init__(data_info=data_info, **kwargs)
        if min_samples_leaf is not None and (not isinstance(min_samples_leaf, numbers.Integral)
                                             or isinstance(min_samples_leaf, bool) or min_samples_leaf < 1):
            raise ValueError(f"min_samples_leaf must be a whole number of 1 or more, not {min_samples_leaf!r}")
        self.max_depth = max_depth
        self.min_samples_leaf = None if min_samples_leaf is None else int(min_samples_leaf)
        # Use provided random_state or fallback to global seed if available
        self.random_state = random_state if random_state is not None else getattr(self, "_seed", None)
        self._trees = None   # the result of fit_cart: no rows of the training table
        self._n_rows = 100
        self.numeric_cols = []
        self.categorical_cols = []
        
    def fit(self, data, batch_size=32):
        """Public fit method that calls train method."""
        self.train(data, batch_size)

    def train(self, train_data, batch_size=32):
        """Override base train method to handle DataFrame input directly."""
        if not isinstance(train_data, pd.DataFrame):
            raise ValueError("CARTSynthesizer only supports DataFrame input, not DataLoader")

        ids = id_columns(train_data)
        if ids:
            logger.warning("CART: these columns look like an ID, because almost each row has a different value: %s. The "
                           "samples contain real values of these columns. If a column identifies a person, such as a "
                           "name or a phone number, remove it before the training.", ", ".join(map(repr, ids)))

        if train_data.shape[1] == 1:
            logger.warning("CART: the table has one column. The samples are copies of real training rows. "
                           "Do not share them as synthetic data.")
        elif self.min_samples_leaf is not None and self.min_samples_leaf < MIN_SAMPLES_LEAF:
            logger.warning("CART: min_samples_leaf is %d. Many samples can be copies of real training rows. "
                           "Use %d or more before you share them.", self.min_samples_leaf, MIN_SAMPLES_LEAF)

        # Skip base class conversion and handle DataFrame directly
        self.start_threading()

        self.numeric_cols = [c for c in train_data.columns if pd.api.types.is_numeric_dtype(train_data[c])]
        self.categorical_cols = [c for c in train_data.columns if c not in self.numeric_cols]
        encoded_df = self._encode_categorical_data(train_data)
        self._fit_trees(encoded_df)
        if train_data.shape[1] > 1 and (self.min_samples_leaf or MIN_SAMPLES_LEAF) >= MIN_SAMPLES_LEAF:
            rate = copy_rate(self._trees, encoded_df, self.random_state)
            if rate > 0.05:
                logger.warning("CART: %.0f%% of the samples in a check are copies of real training rows. Some can be "
                               "equal by chance, mainly in a table with few different values. A larger "
                               "min_samples_leaf gives fewer copies.", 100 * rate)

        print(f"CART: trained on {self._n_rows} rows")
        print(f"Numeric columns: {self.numeric_cols}")
        print(f"Categorical columns: {self.categorical_cols}")

        self.stop_threading()
        
    def _fit_trees(self, encoded_df):
        self._n_rows = len(encoded_df)
        self._trees = fit_cart(encoded_df, self.numeric_cols, random_state=self.random_state,
                               max_depth=self.max_depth,
                               min_samples_leaf=self.min_samples_leaf or default_leaf(len(encoded_df)))

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k not in self._NOT_SAVED}

    def __setstate__(self, state):
        """A model of an earlier version has the training table and no trees. Make the trees, and drop the table."""
        table = state.get("trained_data")
        self.__dict__.update({k: v for k, v in state.items() if k not in self._NOT_SAVED})
        if "_trees" not in state:
            self._trees, self._n_rows = None, 100
        if table is not None:
            logger.warning("CART: this saved model is from an earlier version, and it contains the full training "
                           "table. Do not share the file. Save the model again, and delete the old file.")
            self._fit_trees(table)

    def _encode_categorical_data(self, df):
        """Encode categorical columns to integers for CART training."""
        encoded_df = df.copy()
        self.categorical_encoders = {}
        
        for col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                # Encode categorical column
                categories = pd.Categorical(df[col])
                encoded_df[col] = categories.codes
                # Store mapping for decoding
                self.categorical_encoders[col] = list(categories.categories)
        
        return encoded_df
    
    def _train(self, train_data):
        """Not used - we override train() directly."""
        pass
    
    def _generate(self, n_samples):
        """Generate synthetic samples using CART (decoded version)."""
        synthetic_encoded_df = self._generate_encoded(n_samples)
        return self._decode_categorical_data(synthetic_encoded_df)
    
    def _decode_categorical_data(self, df):
        """Decode categorical columns from integers back to original categories."""
        decoded_df = df.copy()
        
        for col in self.categorical_cols:
            if col in self.categorical_encoders:
                categories = self.categorical_encoders[col]
                # Convert codes back to categories
                codes = df[col].astype(int).clip(0, len(categories) - 1)
                decoded_df[col] = [categories[code] for code in codes]
        
        return decoded_df
    
    def sample(self, n=None, return_dataframe=False):
        """Generate synthetic samples."""
        if n is None:
            n = self._n_rows

        if return_dataframe:
            return self._generate(n)
        return self.generate(n)   # the codes of the training labels
    
    def generate(self, n_samples, condition=None):
        """Generate synthetic samples - called by TableSynthesizer.sample()."""
        # Generate encoded synthetic data first
        synthetic_encoded_df = self._generate_encoded(n_samples)
        # Generate decoded version for DataFrame output
        synthetic_decoded_df = self._decode_categorical_data(synthetic_encoded_df)
        
        # Store both versions
        self._last_generated_encoded_df = synthetic_encoded_df
        self._last_generated_df = synthetic_decoded_df
        
        # Convert encoded version to tensor for TableSynthesizer compatibility
        return torch.tensor(synthetic_encoded_df.values, dtype=torch.float32)
    
    def _generate_encoded(self, n_samples):
        """Generate synthetic samples in encoded format (integers only)."""
        if self._trees is None:
            raise RuntimeError("Model must be trained before generating samples")
        
        return sample_cart(self._trees, n_samples, random_state=self.random_state)

    def decode_samples(self, tensor_samples):
        """Convert tensor samples back to DataFrame - used for return_dataframe=True."""
        # Return the stored DataFrame if available and matches size
        if hasattr(self, '_last_generated_df') and self._last_generated_df.shape[0] == tensor_samples.shape[0]:
            return self._last_generated_df
        else:
            # Fallback: reconstruct DataFrame from tensor (loses original dtypes)
            if self._trees is not None:
                return pd.DataFrame(tensor_samples.numpy(), columns=self._trees["columns"])
            else:
                return pd.DataFrame(tensor_samples.numpy())
