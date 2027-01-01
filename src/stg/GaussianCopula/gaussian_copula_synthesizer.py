from __future__ import annotations

import logging
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch

from ..base import BaseSynthesizer
from ..table_facts import TableFacts

try:
    import sdv
    from sdv.metadata import Metadata
    from sdv.single_table import GaussianCopulaSynthesizer as SDVGaussianCopulaSynthesizer

    SDV_AVAILABLE = True
    # sdv 2.x single-table synthesizers take and return {table_name: DataFrame};
    # sdv 1.x takes and returns a plain DataFrame.
    _SDV_TABLE_DICT_IO = int(sdv.__version__.split(".")[0]) >= 2
except ImportError:
    SDV_AVAILABLE = False
    _SDV_TABLE_DICT_IO = False

_TABLE_NAME = "table"
logger = logging.getLogger(__name__)


def _to_sdv(df: pd.DataFrame):
    return {_TABLE_NAME: df} if _SDV_TABLE_DICT_IO else df


def _from_sdv(result) -> pd.DataFrame:
    if isinstance(result, dict):
        return result[_TABLE_NAME]
    return result


class GaussianCopulaSynthesizer(BaseSynthesizer):
    """
    SDV GaussianCopula wrapper with TableSynthesizer-compatible interfaces.
    """

    _SDV_PARAMS = {
        "enforce_min_max_values",
        "enforce_rounding",
        "locales",
        "default_distribution",
        "numerical_distributions",
    }

    def __init__(self, data_info=None, **kwargs):
        if not SDV_AVAILABLE:
            raise ImportError("sdv package is required for GaussianCopulaSynthesizer")

        self._sdv_kwargs = {}
        for key in list(kwargs.keys()):
            if key in self._SDV_PARAMS:
                self._sdv_kwargs[key] = kwargs.pop(key)

        super().__init__(data_info=data_info, **kwargs)
        self.model: Optional[SDVGaussianCopulaSynthesizer] = None
        self.metadata: Optional[Metadata] = None
        self._table: Optional[TableFacts] = None

    def fit(self, data):
        self.train(data)

    def train(self, train_data, batch_size=32):
        if not isinstance(train_data, pd.DataFrame):
            raise ValueError("GaussianCopulaSynthesizer only supports DataFrame input, not DataLoader")

        self.start_threading()
        self.set_seed(self._seed)

        # detect_from_dataframes exists in sdv 1.34 (our minimum) and 2.x; the singular
        # detect_from_dataframe and SingleTableMetadata are gone in sdv 2.x.
        self.metadata = Metadata.detect_from_dataframes(data={_TABLE_NAME: train_data})
        self._correct_the_column_types(train_data)

        self.model = SDVGaussianCopulaSynthesizer(self.metadata, **self._sdv_kwargs)
        self.model.fit(_to_sdv(train_data))
        self._forget_table(train_data)

        self.stop_threading()

    def _correct_the_column_types(self, table):
        """SDV takes the name of a column as its type, and gives invented values for "city" or "zipcode".

        Learn the real values, but not if almost each row has a different one: they can identify a person.
        """
        info = (self.data_info or {}).get("transform_info", {})
        declared = {name: kind for column in info.values() for name, kind in column.get("transformed_dtypes", {}).items()}
        found = self.metadata.to_dict()["tables"][_TABLE_NAME]
        types, by_name = {}, []
        columns = {str(c): table[c] for c in table.columns}   # SDV changes the names to text
        for name, column in found["columns"].items():
            values = columns[name].dropna()
            if declared.get(name) in ("categorical", "binary"):
                types[name] = "categorical"
                if column.get("pii"):
                    by_name.append(name)
            elif column.get("pii"):   # SDV sets this only from the name
                number = pd.api.types.is_numeric_dtype(values)
                if declared.get(name) == "continuous" or number and (values % 1 != 0).any():
                    types[name] = "numerical"
                else:
                    by_name.append(name)
                    if values.nunique() < 0.95 * len(values):
                        types[name] = "categorical"
        if found.get("primary_key") in types:   # a key can only have invented values
            self.metadata.remove_primary_key(_TABLE_NAME)
        for name, sdtype in types.items():
            self.metadata.update_column(name, _TABLE_NAME, sdtype=sdtype)

        invented, real = ([repr(c) for c in by_name if (c in types) == learned] for learned in (False, True))
        if invented:
            logger.warning("GaussianCopula: the samples have invented values in these columns, because the name looks "
                           "like personal data and almost each row has a different value: %s", ", ".join(invented))
        if real:
            logger.warning("GaussianCopula: the names of these columns look like personal data: %s. The samples contain "
                           "real values of them. If a column identifies a person, remove it before the training.",
                           ", ".join(real))

    def _forget_table(self, table):
        self._table = TableFacts(table)

    def _rows_in_saved_model(self):
        if self._table is not None and "gaussian_kde" in str(self._sdv_kwargs):
            return "the training columns in the order of the rows, because the gaussian_kde distribution needs them"

    def _train(self, train_data):
        pass

    def _sample_with_condition(self, n_samples: int, condition: Dict[str, object]) -> pd.DataFrame:
        assert self.model is not None

        try:
            from sdv.sampling import Condition

            cond = Condition(num_rows=n_samples, column_values=condition)
            sampled = _from_sdv(self.model.sample_from_conditions([cond]))
            if sampled is None or len(sampled) == 0:
                raise RuntimeError("No rows returned from conditional sampling")
            if len(sampled) < n_samples:
                extra = _from_sdv(self.model.sample(num_rows=n_samples - len(sampled)))
                sampled = pd.concat([sampled, extra], ignore_index=True)
            sampled = sampled.head(n_samples)
        except Exception:
            sampled = _from_sdv(self.model.sample(num_rows=n_samples))
            for col, val in condition.items():
                if col in sampled.columns:
                    sampled[col] = val

        return sampled

    def _generate(self, n_samples: int, condition: Optional[Dict[str, object]] = None) -> pd.DataFrame:
        if self.model is None:
            raise RuntimeError("Model must be trained before generating samples")

        # SDV sets a fixed seed at the first sample, so each new or opened model would give the same rows.
        # SDV has no public function for this. The tests find it if the private one changes.
        self.model._set_random_state(int(np.random.randint(2**31)))
        if condition:
            synthetic_df = self._sample_with_condition(n_samples, condition)
        else:
            synthetic_df = _from_sdv(self.model.sample(num_rows=n_samples))

        if self._table is not None:
            synthetic_df = synthetic_df[self._table.columns]

        return synthetic_df

    def _encode_for_tensor(self, df: pd.DataFrame) -> pd.DataFrame:
        encoded_df = df.copy()
        for col in encoded_df.columns:
            if not pd.api.types.is_numeric_dtype(encoded_df[col]):
                encoded_df[col] = self._table.codes(encoded_df[col], col)
        return encoded_df

    def sample(self, n=None, return_dataframe=False):
        if n is None:
            n = self._table.n_rows if self._table is not None else 100

        synthetic_df = self._generate(int(n))
        if return_dataframe:
            return synthetic_df

        encoded_df = self._encode_for_tensor(synthetic_df)
        return torch.tensor(encoded_df.to_numpy(dtype=float, copy=False), dtype=torch.float32)

    def generate(self, n_samples, condition=None):
        synthetic_df = self._generate(int(n_samples), condition=condition)
        synthetic_encoded_df = self._encode_for_tensor(synthetic_df)
        self._last_generated_df = synthetic_df
        self._last_generated_encoded_df = synthetic_encoded_df
        return torch.tensor(
            synthetic_encoded_df.to_numpy(dtype=float, copy=False),
            dtype=torch.float32,
        )

    def decode_samples(self, tensor_samples):
        if (
            hasattr(self, "_last_generated_df")
            and self._last_generated_df is not None
            and self._last_generated_df.shape[0] == tensor_samples.shape[0]
        ):
            return self._last_generated_df

        if self._table is not None:
            return pd.DataFrame(tensor_samples.numpy(), columns=self._table.columns)
        return pd.DataFrame(tensor_samples.numpy())

    def edit(self, x_row_df, intervention: dict, meta=None, n_samples=1):
        condition: Dict[str, object] = {}
        if isinstance(x_row_df, pd.DataFrame) and not x_row_df.empty:
            row = x_row_df.iloc[0]
            for col in x_row_df.columns:
                value = row[col]
                if pd.notna(value):
                    condition[col] = value

        if intervention:
            condition.update(intervention)

        return self._generate(n_samples=int(n_samples), condition=condition)

    def finetune(self, df_adapt, meta=None):
        self.train(df_adapt)
        return self

    def tta(self, df_adapt, meta=None):
        return self
