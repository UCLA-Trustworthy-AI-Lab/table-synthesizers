import numpy as np
import pandas as pd
import torch

from ..base import BaseSynthesizer
from ..private_table import SHARED_SETTINGS, PrivateColumnsMixin, public_dtype
from .dpcart import Categories, fit_tree, sample_tree, tree_depth


class DPCARTSynthesizer(PrivateColumnsMixin, BaseSynthesizer):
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
        unknown = sorted(set(kwargs) - SHARED_SETTINGS)
        if unknown:
            raise TypeError(f"Unknown DPCART settings: {unknown}. "
                            "The setting for each tree is epsilon_per_tree.")
        super().__init__(data_info=data_info, **kwargs)
        self._keep_public_data_info()
        self.max_depth = max_depth
        self.epsilon_per_tree = self._check_epsilon("epsilon_per_tree", epsilon_per_tree)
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
        self._check_settings(train_data)

        self.start_threading()
        self._fit_trees(train_data)
        self.stop_threading()   # not after a failure: it reports "Training completed!"
        self._report_budget(f"epsilon = {self.total_epsilon:g} "
                            f"({len(self.columns)} columns * {self.epsilon_per_tree:g})")

    def _fit_trees(self, df):
        # Fresh entropy without a seed: a known state would make the noise removable.
        rng = np.random.default_rng(self.random_state)
        columns = list(df.columns)
        categorical = self._private_categorical_columns(df)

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
        self._dtypes = [public_dtype(df[c].dtype, domain) for c, domain in zip(columns, domains)]
        self._domains, self._trees, self._noisy_rows = domains, trees, int(noisy_rows)
        self.total_epsilon = len(columns) * self.epsilon_per_tree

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
