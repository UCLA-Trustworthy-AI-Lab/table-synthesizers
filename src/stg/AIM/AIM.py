"""
AIM (Adaptive and Iterative Mechanism) synthesizer for differentially private
tabular data generation.

Wraps SmartNoise's AIMSynthesizer, which implements the full AIM algorithm
from McKenna et al. (2022): "AIM: An Adaptive and Iterative Mechanism for
Differentially Private Synthetic Data" (VLDB 2023).

The algorithm:
  1. Iteratively selects the worst-approximated marginal query
     via the exponential mechanism
  2. Measures it with calibrated Gaussian noise (DP guarantee)
  3. Updates a graphical model (PGM) via mirror descent inference
  4. Repeats until the privacy budget is exhausted
  5. Samples synthetic data from the final graphical model

Dependencies:
  - smartnoise-synth, which brings mbi (private-pgm) from PyPI:
      uv pip install -r requirements-aim.txt --override requirements-aim-overrides.txt
    The override drops pac-synth, which AIM does not use and which has no
    Linux aarch64 wheel. On x86_64, `pip install smartnoise-synth` also works.
"""

from __future__ import annotations

import contextlib
import logging
import math
import time
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch

from ..base import BaseSynthesizer
from ..DPCART.dpcart import Bins, Categories, private_range
from ..private_table import PrivateColumnsMixin, public_dtype

try:
    from snsynth import Synthesizer as SNSynthesizer
    from snsynth.transform import AnonymizationTransformer, LabelTransformer

    AIM_AVAILABLE = True
except ImportError:
    AIM_AVAILABLE = False
    LabelTransformer = object

logger = logging.getLogger(__name__)

# The part of epsilon for the ranges of the columns of a DataLoader, if preprocessor_eps is 0. With 0.1,
# the noise cut the large values of insurance.csv (1338 rows, epsilon 3) in some runs. With 1/3, it did not.
RANGE_SHARE = 1 / 3
# The range of a column with the name *_zscore, as main.py gives it. Its scale is public. The noise can hide
# the range of a small table, and then the column collapses. This range costs nothing.
ZSCORE_RANGE = (-4, 4)
# Without data_info, a column of whole numbers with fewer different values than this is a category.
MAX_LABELS = 150


class FixedCells(LabelTransformer):
    """The codes 0 to size - 1. It does not learn from the data, so an empty cell stays in the model."""

    def __init__(self, size):
        self._size = size
        super().__init__(nullable=False)

    def _clear_fit(self):
        self.categories = list(range(self._size))
        self.labels = {code: code for code in self.categories}
        self.category = self._size
        self.output_width, self._fit_complete = 1, True

    def _fit(self, val):
        pass

    def _fit_finish(self):
        pass


@dataclass
class NumberBins(Bins):
    count: int = 15

    @property
    def bins(self) -> int:
        if self.high <= self.low:
            return 1
        return int(min(self.count, self.high - self.low + 1)) if self.integer else self.count


@contextlib.contextmanager
def _fresh_random_state():
    """SmartNoise selects with the global numpy generator. A known seed would show its choices."""
    state = np.random.get_state()
    np.random.seed(None)
    try:
        yield
    finally:
        np.random.set_state(state)


def _forget_rows(synth):
    """SmartNoise keeps each value of a binned column, and the exact number of rows. Remove them."""
    for transformer in synth._transformer.transformers:
        if hasattr(transformer, "_fit_vals"):
            transformer._fit_vals = []
    synth.num_rows = None


class AIM(PrivateColumnsMixin, BaseSynthesizer):
    """
    Differentially private synthesizer using the AIM algorithm.

    Wraps SmartNoise SDK's ``AIMSynthesizer``, which uses the ``mbi``
    (private-pgm) library for graphical model inference.

    Only supports discrete / categorical data. Continuous columns are
    automatically discretized into bins before synthesis.

    One ``fit()`` costs ``epsilon`` in total. This includes the range of each numeric column that
    is not in ``domain``. ``preprocessor_eps`` is the part for the ranges. A DataFrame with such a
    column needs it. A DataLoader uses 1/3 of ``epsilon`` if it is 0. A ``*_zscore`` column of a
    DataLoader has the range -4 to 4, which costs nothing. A larger value becomes 4.

    :param domain: public facts: ``{"age": (0, 120), "sex": ["f", "m"]}``. The guarantee does not cover
        categories that come from the data.
    :param n_bins: the bins of a numeric column of a DataLoader or of ``domain``.

    The saved model has noisy results and no rows. A load does not train again (#134).
    ``seed`` has no effect on the training, because a known seed would weaken the guarantee.
    """

    def __init__(
        self,
        data_info=None,
        epsilon: float = 1.0,
        delta: float = 1e-9,
        max_model_size: int = 80,
        degree: int = 2,
        num_marginals: Optional[int] = None,
        max_cells: int = 10000,
        rounds: Optional[int] = None,
        preprocessor_eps: float = 0.0,
        n_bins: int = 15,
        prng=None,
        domain=None,
        # Legacy compat (accepted, ignored)
        max_iters: int = 1000,
        structural_zeros=None,
        bounded: bool = True,
        checkpoint_interval_seconds: int = 30,
        epochs=None,
        **kwargs,
    ):
        if not AIM_AVAILABLE:
            raise ImportError(
                "AIM requires smartnoise-synth. Install with:\n"
                "  uv pip install -r requirements-aim.txt "
                "--override requirements-aim-overrides.txt\n"
                "On x86_64, `pip install smartnoise-synth` also works."
            )

        super().__init__(
            data_info=data_info,
            checkpoint_interval_seconds=checkpoint_interval_seconds,
            epochs=epochs or 1,
            **kwargs,
        )

        self._keep_public_data_info()
        if not 0 <= preprocessor_eps < epsilon:
            raise ValueError(f"preprocessor_eps is a part of epsilon ({epsilon}), got {preprocessor_eps}")

        # AIM parameters
        self.domain = dict(domain or {})
        self.missing_columns = None
        self.epsilon = epsilon
        self.delta = delta
        self.max_model_size = max_model_size
        self.degree = degree
        self.num_marginals = num_marginals
        self.max_cells = max_cells
        self.rounds = rounds
        self.preprocessor_eps = preprocessor_eps
        self.n_bins = n_bins
        self.prng = prng if prng is not None else np.random

        # State
        self._aim_synth = None  # SmartNoise AIMSynthesizer instance
        self._column_names = []
        self._dtypes: Dict[str, np.dtype] = {}
        # The sorted categories of each column that is not a number.
        self._categories: Dict[str, pd.Index] = {}
        # The cells of each column that this class encodes. SmartNoise encodes the other columns.
        self._domains: Dict[str, object] = {}
        self._last_sample = (None, None)  # the last tensor of generate(), and the same rows as a table
        self.model = None  # kept for checkpoint compat
        self.model_loaded = False

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(self, data, batch_size=32):
        self.train(data, batch_size)

    def train(self, train_data, batch_size=32):
        if not isinstance(train_data, pd.DataFrame) and not hasattr(train_data, "dataset"):
            raise ValueError("train_data must be either a pandas DataFrame or a torch DataLoader")
        self.start_threading()
        try:
            self._train(train_data)
        finally:
            # Must run on failure too: start_threading() starts a non-daemon
            # timer that reschedules itself, so a skipped stop_threading()
            # keeps the process alive after train() raises (as in
            # BaseSynthesizer.train).
            self.stop_threading()

    def _train(self, train_data):
        st = time.time()
        logger.info("Training AIM model (epsilon=%.2f)...", self.epsilon)
        if isinstance(train_data, pd.DataFrame):
            self._check_settings(train_data)
            df, spent = train_data, 0.0
            categorical = set(self._find_categorical_columns(df))
            domains, codes = {}, {}
            for col in self.domain:
                domains[col], codes[col] = (self._encode_categories(df[col]) if col in categorical
                                            else self._encode_number(df[col], self.domain[col]))
        else:
            df, categorical = self._table_from_loader(train_data)
            self._check_settings(df)
            domains, codes, spent = self._encode_loader_table(df, categorical)

        encoded = df.assign(**codes) if codes else df
        synth = SNSynthesizer.create(
            "aim",
            epsilon=self.epsilon - spent,
            delta=self.delta,
            max_model_size=self.max_model_size,
            degree=self.degree,
            num_marginals=self.num_marginals,
            max_cells=self.max_cells,
            rounds=self.rounds,
            verbose=False,
        )
        with _fresh_random_state():
            synth.fit(
                encoded,
                transformer={col: FixedCells(domain.size) for col, domain in domains.items()} or None,
                preprocessor_eps=0.0 if spent else self.preprocessor_eps,
            )
        self._warn_about_uncovered_facts(synth, df, categorical, domains)
        _forget_rows(synth)

        self._column_names = list(df.columns)
        self._domains = domains
        self._dtypes, self._categories = {}, {}
        for col, transformer in zip(df.columns, synth._transformer.transformers):
            # SmartNoise gives random text for emails and other personal data. Keep none of the real values.
            replaced = isinstance(transformer, AnonymizationTransformer) and not pd.api.types.is_numeric_dtype(df[col])
            self._dtypes[col] = (np.dtype(object) if replaced else
                                 public_dtype(df[col].dtype, domains[col]) if col in domains else df[col].dtype)
            if not pd.api.types.is_numeric_dtype(df[col]):
                self._categories[col] = (pd.Index([], dtype=object) if replaced else
                                         domains[col].values if col in domains else pd.Categorical(df[col]).categories)
        self._last_sample = (None, None)
        self._aim_synth = self.model = synth  # model: for checkpoint compat
        self.model_loaded = True
        logger.info("AIM training completed in %.2fs", time.time() - st)

    def _table_from_loader(self, loader):
        """The rows of a DataLoader as a table, and its categorical columns. data_info gives both, if it is set."""
        rows = np.concatenate([batch.detach().cpu().numpy() for batch in loader], axis=0)
        names, categorical = [], set()
        for name, info in (self.data_info or {}).get("transform_info", {}).items():
            width = info["end_idx"] - info["start_idx"]
            own = list(info["transformed_dtypes"])
            columns = own if len(own) == width else [f"{name}_{i}" for i in range(width)]
            names += columns
            if info["original_dtype"] in ("categorical", "binary"):
                categorical.update(columns)
        if names and len(names) != rows.shape[1]:
            raise ValueError(f"The data has {rows.shape[1]} columns, but data_info describes {len(names)}.")
        df = pd.DataFrame(rows, columns=names or [f"col_{i}" for i in range(rows.shape[1])])
        whole = [col for col in df if not df[col].isna().any() and (df[col] % 1 == 0).all()]
        if not names:
            categorical = {col for col in whole if df[col].nunique() < MAX_LABELS}
            self._warn("there is no data_info, so the type of each column comes from the data, and the "
                       "privacy guarantee does not cover it.")
        return df.astype({col: "int64" for col in whole if col in categorical}), categorical

    def _encode_loader_table(self, df, categorical):
        """The cells and codes of all columns, and the budget for the ranges."""
        public = {col: ZSCORE_RANGE for col in df if str(col).endswith("_zscore")} | self.domain
        unknown = [col for col in df if col not in categorical and col not in public]
        spent = (self.preprocessor_eps or RANGE_SHARE * self.epsilon) if unknown else 0.0
        domains, codes = {}, {}
        for col in df:
            domains[col], codes[col] = (self._encode_categories(df[col]) if col in categorical
                                        else self._encode_number(df[col], public.get(col), spent / max(len(unknown), 1)))
        return domains, codes, spent

    def _encode_number(self, series, limits, epsilon=None):
        values = pd.to_numeric(series).to_numpy(dtype=np.float64, na_value=np.nan)
        if limits is not None:
            low, high = map(float, limits)
            if not (math.isfinite(low) and math.isfinite(high) and low <= high):
                raise ValueError(f"domain of {series.name!r} must be (low, high), got {(low, high)}")
        else:
            low, high, found = private_range(values[~np.isnan(values)], epsilon, np.random.default_rng())
            if not found:  # a noisy result, so the warning tells nothing private
                self._warn(f"the noise hides the range of {series.name!r}, so the model uses {low:g} to {high:g}. "
                           "Give the range in `domain`, use more rows, or use a larger epsilon.")
        cells = NumberBins(low, high, pd.api.types.is_integer_dtype(series.dtype), bool(np.isnan(values).any()),
                           self.n_bins)
        return cells, cells.encode(values)

    def _warn_about_uncovered_facts(self, synth, df, categorical, domains):
        from_data = [col for col, transformer in zip(df.columns, synth._transformer.transformers)
                     if col not in self.domain and (col in categorical if col in domains
                                                    else isinstance(transformer, LabelTransformer))]
        if from_data:
            self._warn(f"the categories of {from_data} come from the data, and the privacy guarantee does "
                       "not cover them. Give them in `domain` if they are secret.")
        self._warn("which columns have missing values comes from the data, and the privacy guarantee does "
                   "not cover it.")

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    def _decode_cells(self, table):
        """Change the codes of the columns that this class encoded back to values (#84)."""
        for col, domain in self._domains.items():
            codes = table[col].to_numpy(dtype=np.int64)
            if isinstance(domain, Categories):
                codes = np.where(codes == len(domain.values), -1, codes)
                table[col] = pd.Series(pd.Categorical.from_codes(codes, domain.values)).astype(domain.values.dtype)
            else:
                table[col] = domain.decode(codes, self.prng)
        return table

    def _sample_table(self, n):
        """n rows in the format of the training table: the same names, types and categories."""
        if self._aim_synth is None:
            raise RuntimeError("Model must be trained before generating samples")

        logger.info("Generating %d samples...", n)
        table = self._aim_synth.sample(int(n))
        if self._column_names and len(table.columns) == len(self._column_names):
            table.columns = self._column_names
        return self._restore_types(self._decode_cells(table))

    def _restore_types(self, table):
        for col, dtype in self._dtypes.items():
            # A whole number or a boolean cannot be missing.
            whole = pd.api.types.is_integer_dtype(dtype) or pd.api.types.is_bool_dtype(dtype)
            if not (whole and table[col].isna().any()):
                table[col] = table[col].astype(dtype)
        return table

    def _to_tensor(self, table):
        """One number for each column. Text gives the position in the sorted categories. A missing value gives NaN."""
        columns = []
        for col in table.columns:
            if col in self._categories:
                codes = pd.Categorical(table[col], categories=self._categories[col]).codes
                columns.append(np.where(codes < 0, np.nan, codes))
            else:
                columns.append(table[col].to_numpy(dtype=float, na_value=np.nan))
        return torch.tensor(np.column_stack(columns), dtype=torch.float32)

    def _generate(self, n, condition=None):
        table = self._sample_table(n)
        samples = self._to_tensor(table)
        self._last_sample = (samples, table)
        return samples

    def decode_samples(self, samples):
        """The output of generate() as a DataFrame with the types of the training table (#123)."""
        last, table = self._last_sample
        if samples is last:
            return table.copy()  # exact: float32 cannot hold each value, for example a large whole number
        out = pd.DataFrame(samples.detach().cpu().double().numpy(), columns=self._column_names)
        for col, categories in self._categories.items():
            out[col] = pd.Series(pd.Categorical.from_codes(out[col].fillna(-1).astype(int), categories)).astype(object)
        return self._restore_types(out)

    def sample(self, n=None, return_dataframe=False):
        if n is None:
            # The noisy number of rows. The exact number is not a part of the model.
            n = max(1, round(float(self._aim_synth.synthesizer.total))) if self._aim_synth is not None else 100
        table = self._sample_table(n)
        return table if return_dataframe else self._to_tensor(table)

    def generate(self, n_samples, condition=None):
        return self._generate(int(n_samples), condition)

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    # The settings, and the results of the training. No rows of the training table (#134).
    _STATE = ("epsilon", "delta", "max_model_size", "degree", "num_marginals", "max_cells", "rounds",
              "preprocessor_eps", "n_bins", "domain", "_column_names", "_dtypes", "_categories", "_domains",
              "_aim_synth")

    def get_state(self):
        return {name: getattr(self, name) for name in self._STATE}

    def load_state(self, checkpoint):
        from pathlib import Path

        state = (
            torch.load(checkpoint, weights_only=False)
            if isinstance(checkpoint, (str, Path))
            else checkpoint
        )
        if "stored_data" in state:
            raise ValueError(
                "This AIM checkpoint is from an old version. It contains the training table, so do not share "
                "it. A load would train again and spend the privacy budget again. Train the model again, "
                "save it, and delete the old file (#134).")
        for name in self._STATE:
            setattr(self, name, state[name])
        self._last_sample = (None, None)
        self.model = self._aim_synth
        self.model_loaded = self._aim_synth is not None

    # ------------------------------------------------------------------
    # Legacy compat
    # ------------------------------------------------------------------

    def init_model(self, train_data):
        if self.model_loaded:
            return

    def default_params(self):
        return {
            "epsilon": self.epsilon,
            "delta": self.delta,
            "max_model_size": self.max_model_size,
            "degree": self.degree,
            "num_marginals": self.num_marginals,
            "max_cells": self.max_cells,
        }
