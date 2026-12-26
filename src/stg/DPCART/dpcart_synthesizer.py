import inspect
import math
import warnings
from dataclasses import fields

import numpy as np
import pandas as pd
import torch

from ..base import BaseSynthesizer
from ..training import TrainingSettings
from .dpcart import Bins, Categories, fit_tree, private_range, sample_tree, tree_depth

# Keys that a caller can pass and DPCART does not use: the arguments of
# BaseSynthesizer, the shared training settings, and the descriptive keys of
# config/default_*.json and of a run config.
_ACCEPTED = (
    set(inspect.signature(BaseSynthesizer.__init__).parameters) - {"self", "kwargs"}
    | {f.name for f in fields(TrainingSettings)}
    | {"model_type", "description", "speedup", "quality", "backend", "N"}
)


def _warn(text):
    """Warn and also print: some modules of stg turn all warnings off."""
    print(f"DPCART warning: {text}")
    warnings.warn(f"DPCART: {text}", stacklevel=2)


def _public_dtype(dtype, domain):
    """The dtype without facts from the data: a category dtype holds the categories that occur in the data."""
    if isinstance(dtype, pd.CategoricalDtype):
        return pd.CategoricalDtype(domain.values, dtype.ordered)
    return dtype


class DPCARTSynthesizer(BaseSynthesizer):
    """
    Decision trees with differential privacy (epsilon-DP for one added or removed row).

    Each column gets one tree on the columns before it. A tree costs ``epsilon_per_tree``,
    so ``fit()`` costs ``total_epsilon`` = number of columns * ``epsilon_per_tree``.
    A second ``fit()`` on the same data costs the same again. ``sample()`` costs nothing,
    and the model keeps no training data. See dpcart.py for the mechanism, the proof
    and the assumptions.

    ``domain`` gives the public facts about the columns: ``(low, high)`` for a numeric
    column, or a list of the possible values for a categorical column. ``missing_columns``
    is the list of the columns that can have missing values (``[]`` for none). Without them:

    - the range of a numeric column is found with a part of the budget of its tree.
    - the categories come from the data, and the guarantee does not cover them. If the
      existence of a category is a secret (for example, a name), give the list or drop the column.
    - the columns with missing values come from the data, and the guarantee does not cover this.

    ``fit()`` gives a warning for each of these cases. Its errors about wrong values show
    facts about the data, so do not publish them.

    Values outside a range move to its limit. The guarantee starts at the table that
    ``fit()`` gets: z-scores and class labels that another program made from the raw
    data are not covered.

    Use ``random_state`` or ``seed`` only for tests. A person who knows the seed can remove the noise.
    Only supports DataFrame input (not DataLoader).
    """

    def __init__(self, data_info=None, max_depth=None, epsilon_per_tree=1.0, random_state=None, domain=None,
                 missing_columns=None, **kwargs):
        # BaseSynthesizer ignores unknown arguments. Here that would run with the
        # default epsilon_per_tree when the caller asked for a different value.
        unknown = sorted(set(kwargs) - _ACCEPTED)
        if unknown:
            raise TypeError(f"Unknown DPCART settings: {unknown}. "
                            "The setting for each tree is epsilon_per_tree.")
        if not (math.isfinite(epsilon_per_tree) and epsilon_per_tree > 0):
            raise ValueError(f"epsilon_per_tree must be a positive number, got {epsilon_per_tree}")
        super().__init__(data_info=data_info, **kwargs)
        if self.data_info:
            # Keep only the column types. data_info also has the exact share of each class.
            self.data_info = {"transform_info": {
                name: {"transformed_dtypes": dict(info.get("transformed_dtypes", {}))}
                for name, info in self.data_info.get("transform_info", {}).items()}}
        self.max_depth = max_depth
        self.epsilon_per_tree = float(epsilon_per_tree)
        self.random_state = random_state if random_state is not None else self._seed
        self.domain = dict(domain or {})
        self.missing_columns = None if missing_columns is None else list(missing_columns)
        self.total_epsilon = None
        self.columns = None
        self.numeric_cols = []
        self.categorical_cols = []

    def fit(self, data, batch_size=32):
        """Public fit method that calls train method."""
        self.train(data, batch_size)

    def train(self, train_data, batch_size=32):
        """Fit one private tree for each column. Only the noisy results stay in the model."""
        if not isinstance(train_data, pd.DataFrame):
            raise ValueError("DPCARTSynthesizer only supports DataFrame input, not DataLoader")
        for setting, names in (("domain", self.domain), ("missing_columns", self.missing_columns or [])):
            unknown = sorted(set(names) - set(train_data.columns), key=str)
            if unknown:
                raise ValueError(f"{setting} names columns that are not in the data: {unknown}")

        self.start_threading()
        try:
            self._fit_trees(train_data)
        finally:
            self.stop_threading()
        budget = f"{self.total_epsilon:g} ({len(self.columns)} columns * {self.epsilon_per_tree:g})"
        if self.random_state is None:
            print(f"DPCART: total privacy budget epsilon = {budget}")
        else:
            print(f"DPCART: noise level epsilon = {budget}, but NO privacy guarantee")
            _warn("random_state or seed is set. A person who knows it can remove the noise, and the "
                          "saved model contains it. Use a seed only for tests.")

    def _fit_trees(self, df):
        # Fresh entropy without a seed: a known state would make the noise removable.
        rng = np.random.default_rng(self.random_state)
        columns = list(df.columns)
        declared = set(self._find_categorical_columns(df))
        # A boolean column has the public values False and True.
        categorical = [c for c in columns if c in declared or pd.api.types.is_bool_dtype(df[c].dtype)]
        from_data = [c for c in categorical if c not in self.domain
                     and not pd.api.types.is_bool_dtype(df[c].dtype)]
        if from_data:
            _warn(f"the categories of {from_data} come from the data, and the privacy "
                          "guarantee does not cover them. Give them in `domain` if they are secret.")

        if self.missing_columns is None:
            _warn("which columns have missing values comes from the data, and the privacy "
                          "guarantee does not cover it. Give the list in `missing_columns`.")

        domains, codes, trees, noisy_rows = [], [], [], None
        for j, col in enumerate(columns):
            epsilon = self.epsilon_per_tree
            if col in categorical:
                domain, target = self._encode_categories(df[col])
            else:
                domain, target, epsilon = self._encode_numbers(df[col], epsilon, rng)
            if j == 0:
                depth = 0
            else:
                depth = tree_depth(noisy_rows, domain.size, epsilon, self.max_depth)
            tree, noisy_count = fit_tree(codes, target, domains, domain.size, depth, epsilon, rng)
            if j == 0:
                noisy_rows = max(noisy_count, 1)
            domains.append(domain)
            codes.append(target)
            trees.append(tree)

        self.columns = columns
        self.categorical_cols = categorical
        self.numeric_cols = [c for c in columns if c not in categorical]
        self._dtypes = [_public_dtype(df[c].dtype, domain) for c, domain in zip(columns, domains)]
        self._domains, self._trees, self._noisy_rows = domains, trees, int(noisy_rows)
        self.total_epsilon = len(columns) * self.epsilon_per_tree

    def _encode_categories(self, series):
        if series.name in self.domain:
            values = pd.Index(list(self.domain[series.name]))
        elif pd.api.types.is_bool_dtype(series.dtype):
            values = pd.Index([False, True])
        else:
            values = pd.Categorical(series).categories
        codes = values.get_indexer(series)
        missing = series.isna().to_numpy()
        if ((codes < 0) & ~missing).any():
            raise ValueError(f"Column {series.name!r} has values that are not in its domain")
        domain = Categories(values, self._can_be_missing(series.name, missing))
        return domain, np.where(missing, len(values), codes).astype(np.int64)

    def _can_be_missing(self, name, missing) -> bool:
        if self.missing_columns is None:
            return bool(missing.any())
        if missing.any() and name not in self.missing_columns:
            raise ValueError(f"Column {name!r} has missing values, but it is not in missing_columns")
        return name in self.missing_columns

    def _encode_numbers(self, series, epsilon, rng):
        """The bins of a numeric column, its codes, and the budget that is left for its tree."""
        values = pd.to_numeric(series).to_numpy(dtype=np.float64, na_value=np.nan)
        integer = pd.api.types.is_integer_dtype(series.dtype)
        if series.name in self.domain:
            low, high = map(float, self.domain[series.name])
            if not (math.isfinite(low) and math.isfinite(high) and low <= high):
                raise ValueError(f"domain of {series.name!r} must be (low, high), got {(low, high)}")
        else:
            low, high, found = private_range(values[~np.isnan(values)], epsilon / 3, rng)
            epsilon *= 2 / 3
            if not found:  # a noisy result, so the warning tells nothing private
                _warn(f"the noise hides the range of {series.name!r}, so its values can be "
                              "far too large or too small. Give the range in `domain`, use more rows, or "
                              "use a larger epsilon_per_tree.")
            if integer:
                low, high = math.ceil(low), max(math.ceil(low), math.ceil(high) - 1)  # high is not in the range
        domain = Bins(low, high, integer, self._can_be_missing(series.name, np.isnan(values)))
        return domain, domain.encode(values), epsilon

    def _train(self, train_data):
        """Not used - we override train() directly."""
        pass

    def _generate_codes(self, n):
        if self.columns is None:
            raise RuntimeError("Model must be trained before generating samples")
        rng = np.random.default_rng(self.random_state)
        codes = []
        for tree in self._trees:
            codes.append(sample_tree(tree, codes, n, rng))
        return codes, rng

    def _generate_both(self, n):
        """The same rows as a DataFrame in the format of the input, and as numbers."""
        codes, rng = self._generate_codes(n)
        decoded, encoded = {}, {}
        for col, domain, dtype, code in zip(self.columns, self._domains, self._dtypes, codes):
            if isinstance(domain, Categories):
                code = np.where(code == len(domain.values), -1, code)
                values = pd.Series(pd.Categorical.from_codes(code, domain.values))
                decoded[col] = values.astype(dtype)
                # Text gets the position in the list. Whole-number labels stay as they are.
                encoded[col] = values.astype(float) if pd.api.types.is_numeric_dtype(domain.values) else code
            else:
                encoded[col] = values = domain.decode(code, rng)
                decoded[col] = pd.Series(values).astype(dtype)
        return pd.DataFrame(decoded, columns=self.columns), pd.DataFrame(encoded, columns=self.columns)

    def _generate(self, n_samples):
        """Generate synthetic samples in the format of the input."""
        return self._generate_both(n_samples)[0]

    def sample(self, n=None, return_dataframe=False):
        """Generate synthetic samples. Without n, the number of rows is the noisy count of the training rows."""
        if n is None:
            n = getattr(self, "_noisy_rows", 100)
        return self._generate(n) if return_dataframe else self.generate(n)

    def generate(self, n_samples, condition=None):
        """Generate synthetic samples - called by TableSynthesizer.sample()."""
        self._last_generated_df, encoded = self._generate_both(n_samples)
        return torch.tensor(encoded.to_numpy(dtype=np.float32), dtype=torch.float32)

    def decode_samples(self, tensor_samples):
        """Convert tensor samples back to DataFrame - used for return_dataframe=True."""
        # Return the stored DataFrame if available and matches size
        if hasattr(self, '_last_generated_df') and self._last_generated_df.shape[0] == tensor_samples.shape[0]:
            return self._last_generated_df
        # Fallback: the numbers only (loses original dtypes)
        return pd.DataFrame(tensor_samples.numpy(), columns=self.columns)
