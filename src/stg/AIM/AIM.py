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

import logging
import time
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch

from ..base import BaseSynthesizer

try:
    from snsynth import Synthesizer as SNSynthesizer

    AIM_AVAILABLE = True
except ImportError:
    AIM_AVAILABLE = False

logger = logging.getLogger(__name__)


class AIM(BaseSynthesizer):
    """
    Differentially private synthesizer using the AIM algorithm.

    Wraps SmartNoise SDK's ``AIMSynthesizer``, which uses the ``mbi``
    (private-pgm) library for graphical model inference.

    Only supports discrete / categorical data. Continuous columns are
    automatically discretized into bins before synthesis.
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

        # AIM parameters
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
        self.stored_data: Optional[pd.DataFrame] = None
        self._column_names = []
        self._dtypes: Dict[str, np.dtype] = {}
        # Bin edges of each continuous column, so the output gives values, not bin numbers (#84).
        self._bin_edges: Dict[str, list] = {}
        self.model = None  # kept for checkpoint compat
        self.model_loaded = False

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(self, data, batch_size=32):
        self.train(data, batch_size)

    def train(self, train_data, batch_size=32):
        if not isinstance(train_data, pd.DataFrame):
            # If DataLoader, delegate to base class which calls _train
            super().train(train_data, batch_size)
            return

        self.start_threading()
        try:
            st = time.time()
            logger.info("Training AIM model (epsilon=%.2f)...", self.epsilon)

            self.stored_data = train_data.copy()
            self._column_names = list(train_data.columns)
            self._dtypes = {col: train_data[col].dtype for col in train_data.columns}

            # Create SmartNoise AIM synthesizer
            self._aim_synth = SNSynthesizer.create(
                "aim",
                epsilon=self.epsilon,
                delta=self.delta,
                max_model_size=self.max_model_size,
                degree=self.degree,
                num_marginals=self.num_marginals,
                max_cells=self.max_cells,
                rounds=self.rounds,
                verbose=False,
            )

            # Fit on the DataFrame
            # preprocessor_eps allocates part of the privacy budget for data
            # preprocessing (discretization). 0.0 means no DP preprocessing.
            self._aim_synth.fit(
                train_data,
                preprocessor_eps=self.preprocessor_eps,
            )

            self.model = self._aim_synth  # for checkpoint compat
            self.model_loaded = True

            logger.info("AIM training completed in %.2fs", time.time() - st)
        finally:
            # Must run on failure too: start_threading() starts a non-daemon
            # timer that reschedules itself, so a skipped stop_threading()
            # keeps the process alive after train() raises (as in
            # BaseSynthesizer.train).
            self.stop_threading()

    def _train(self, train_dataloader):
        """Handle DataLoader input by converting to DataFrame first."""
        all_data = []
        for batch in train_dataloader:
            all_data.append(batch.detach().cpu().numpy())

        data = np.concatenate(all_data, axis=0)
        num_cols = data.shape[1]
        columns = [f"col_{i}" for i in range(num_cols)]
        df = pd.DataFrame(data, columns=columns)

        # Discretize continuous columns for AIM. Keep the bin edges, so that
        # _decode_bins can change the sampled bin numbers back to values (#84).
        self._bin_edges = {}
        for col in df.columns:
            if not (df[col] == df[col].astype(int)).all():
                binned, edges = pd.cut(
                    df[col], bins=self.n_bins, labels=False, duplicates="drop", retbins=True
                )
                df[col] = binned.fillna(0).astype(int)
                self._bin_edges[col] = [float(e) for e in edges]
            else:
                df[col] = df[col].astype(int)

        self.stored_data = df.copy()
        self._column_names = list(df.columns)
        self._dtypes = {col: df[col].dtype for col in df.columns}

        self._aim_synth = SNSynthesizer.create(
            "aim",
            epsilon=self.epsilon,
            delta=self.delta,
            max_model_size=self.max_model_size,
            degree=self.degree,
            num_marginals=self.num_marginals,
            max_cells=self.max_cells,
            rounds=self.rounds,
            verbose=False,
        )
        self._aim_synth.fit(df, preprocessor_eps=self.preprocessor_eps)
        self.model = self._aim_synth
        self.model_loaded = True

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    def _decode_bins(self, samples_df: pd.DataFrame) -> pd.DataFrame:
        """Change the bin numbers of each continuous column to values in that bin (#84).

        Each value is uniform between the two edges of its bin. pd.cut widens the
        lowest edge by 0.1% of the range, so clip to the real minimum and maximum.
        """
        if not self._bin_edges:
            return samples_df
        out = samples_df.copy()
        for col, edges in self._bin_edges.items():
            if col not in out.columns:
                continue
            edges = np.asarray(edges, dtype=float)
            idx = np.clip(pd.to_numeric(out[col], errors="coerce").fillna(0).astype(int),
                          0, len(edges) - 2).to_numpy()
            lo, hi = edges[idx], edges[idx + 1]
            values = lo + (hi - lo) * self.prng.uniform(0.0, 1.0, size=len(idx))
            low_edge = edges[0] + (edges[-1] - edges[0]) * 0.001 / 1.001
            out[col] = np.clip(values, low_edge, edges[-1])
        return out

    def _generate(self, n, condition=None):
        if self._aim_synth is None:
            raise RuntimeError("Model must be trained before generating samples")

        logger.info("Generating %d samples...", n)
        samples_df = self._aim_synth.sample(n)

        # Ensure column names match
        if self._column_names and len(samples_df.columns) == len(self._column_names):
            samples_df.columns = self._column_names

        samples_df = self._decode_bins(samples_df)

        # Return as tensor (base class interface)
        data = samples_df.to_numpy(dtype=float, na_value=0)
        return torch.tensor(data, dtype=torch.float32)

    def sample(self, n=None, return_dataframe=False):
        if n is None:
            n = len(self.stored_data) if self.stored_data is not None else 100

        if self._aim_synth is None:
            raise RuntimeError("Model must be trained before sampling")

        samples_df = self._aim_synth.sample(int(n))

        # Ensure column names match
        if self._column_names and len(samples_df.columns) == len(self._column_names):
            samples_df.columns = self._column_names

        samples_df = self._decode_bins(samples_df)

        if return_dataframe:
            return samples_df

        # Encode categorical columns to numeric for tensor output
        encoded_df = samples_df.copy()
        for col in encoded_df.columns:
            if not pd.api.types.is_numeric_dtype(encoded_df[col]):
                encoded_df[col] = pd.Categorical(encoded_df[col]).codes
        data = encoded_df.to_numpy(dtype=float)
        return torch.tensor(data, dtype=torch.float32)

    def generate(self, n_samples, condition=None):
        return self._generate(int(n_samples), condition)

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def get_state(self):
        return {
            "stored_data": self.stored_data,
            "column_names": self._column_names,
            "dtypes": {k: str(v) for k, v in self._dtypes.items()},
            "epsilon": self.epsilon,
            "delta": self.delta,
            "max_model_size": self.max_model_size,
            "degree": self.degree,
            "num_marginals": self.num_marginals,
            "max_cells": self.max_cells,
            "rounds": self.rounds,
            "preprocessor_eps": self.preprocessor_eps,
            "bin_edges": self._bin_edges,
        }

    def load_state(self, checkpoint):
        from pathlib import Path

        state = (
            torch.load(checkpoint, weights_only=False)
            if isinstance(checkpoint, (str, Path))
            else checkpoint
        )
        self.stored_data = state.get("stored_data")
        self._column_names = state.get("column_names", [])
        self._dtypes = {
            k: np.dtype(v) for k, v in state.get("dtypes", {}).items()
        }
        self.epsilon = state.get("epsilon", self.epsilon)
        self.delta = state.get("delta", self.delta)
        self.max_model_size = state.get("max_model_size", self.max_model_size)
        self.degree = state.get("degree", self.degree)
        self._bin_edges = state.get("bin_edges", {})

        # Re-train from stored data if available
        if self.stored_data is not None:
            self.train(self.stored_data)
        self.model_loaded = True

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
