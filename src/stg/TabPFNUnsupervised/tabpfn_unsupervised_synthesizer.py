from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from ..base import BaseSynthesizer
from ..label_codes import label_codes

try:
    from tabpfn import TabPFNClassifier, TabPFNRegressor
    from tabpfn.constants import ModelVersion
    from tabpfn_extensions.unsupervised import TabPFNUnsupervisedModel

    TABPFN_EXTENSIONS_AVAILABLE = True
except ImportError:
    TABPFN_EXTENSIONS_AVAILABLE = False

# TabPFN predicts a column as labels up to this number of labels. Above it, the column is a number.
MAX_LABELS = 10


class TabPFNUnsupervisedSynthesizer(BaseSynthesizer):
    """
    Unsupervised synthetic data generator using TabPFN-extensions.

    Wraps ``tabpfn_extensions.unsupervised.TabPFNUnsupervisedModel`` which uses
    TabPFN for density estimation and sample generation without requiring a
    target column.

    A number in the samples is never below the minimum or above the maximum of the training data.
    """

    def __init__(
        self,
        data_info=None,
        t: float = 1.0,
        n_permutations: int = 3,
        device: str = "auto",
        model_version: str = "v2",
        **kwargs,
    ):
        if not TABPFN_EXTENSIONS_AVAILABLE:
            raise ImportError(
                "TabPFNUnsupervisedSynthesizer requires tabpfn and tabpfn-extensions. "
                "Install with: pip install tabpfn tabpfn-extensions"
            )

        super().__init__(data_info=data_info, **kwargs)
        self.t = t
        self.n_permutations = n_permutations
        self._device_str = device
        # The v2 weights download without a token. The newer default weights
        # of tabpfn (v2.5 and later) need a license that a person accepts in
        # a browser, so CI and jobs cannot download them (#44).
        self.model_version = self._check_version(model_version)

        self.model: Optional[TabPFNUnsupervisedModel] = None
        self.stored_data: Optional[pd.DataFrame] = None
        self._column_names: List[str] = []
        self._categorical_columns: List[str] = []

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def fit(self, data):
        self.train(data)

    def train(self, train_data, batch_size=32):
        if not isinstance(train_data, pd.DataFrame):
            raise ValueError(
                "TabPFNUnsupervisedSynthesizer only supports DataFrame input, not DataLoader"
            )

        self.start_threading()

        self.stored_data = train_data.copy()
        self._column_names = list(train_data.columns)

        # Build the unsupervised model
        device = self._resolve_device()
        version = ModelVersion(self.model_version)
        clf = TabPFNClassifier.create_default_for_version(version, device=device)
        reg = TabPFNRegressor.create_default_for_version(version, device=device)
        self.model = TabPFNUnsupervisedModel(clf, reg)

        self._categorical_columns = [
            col for col in train_data.columns
            if col in self._find_categorical_columns(train_data) or pd.api.types.is_bool_dtype(train_data[col])
        ]
        self._fit_columns(train_data)
        # The library also takes a number column with few values as labels, and then gives the position
        # of each value: 0 and 1 for 5 and 10. So give it positions, and change them back in the samples.
        found = getattr(self.model, "categorical_features", None) or [] if self._plan else []
        numbers = {self._plan[i][0] for i in found if self._plan[i][1] == "number"}
        if numbers:
            self._categorical_columns = [
                col for col in train_data.columns if col in self._categorical_columns or col in numbers
            ]
            self._fit_columns(train_data)
        self.stop_threading()

    def _fit_columns(self, table):
        """Make the numbers for TabPFN. ``_plan`` says what each of its columns is: (name, kind, labels).

        A missing value is one more label. For numbers, and for many labels, a column of the kind "gap"
        says which values are missing. TabPFN does not get a column with only one value.
        """
        self._plan, columns = [], []
        for name in self._column_names:
            values, gaps = table[name], table[name].isna().to_numpy()
            if values.nunique(dropna=False) < 2:
                continue
            if name in self._categorical_columns:
                known = pd.Categorical(values).remove_unused_categories()
                labels, numbers = known.categories, known.codes.astype(float)
                gap_is_label = gaps.any() and len(labels) < MAX_LABELS
                fill = len(labels) if gap_is_label else np.bincount(known.codes[~gaps]).argmax()
            else:
                labels, numbers = None, pd.to_numeric(values).astype(float).to_numpy(dtype=float, na_value=np.nan)
                gap_is_label, fill = False, np.median(numbers[~gaps])
            if gaps.any() and not gap_is_label:
                self._plan.append((name, "gap", None))   # before its column, so that the column can use it
                columns.append(gaps.astype(float))
            self._plan.append((name, "number" if labels is None else "label", labels))
            columns.append(np.where(gaps, fill, numbers))
        if columns:
            self.model.set_categorical_features([i for i, (_, kind, _) in enumerate(self._plan) if kind != "number"])
            self.model.fit(np.column_stack(columns))

    def _decode_columns(self, array: np.ndarray, n_samples: int) -> pd.DataFrame:
        """Change the output of TabPFN to the columns of the table."""
        assert self.stored_data is not None
        done, gaps = {}, {}
        for values, (name, kind, labels) in zip(array.T, self._plan):
            dtype = self.stored_data[name].dtype
            if kind == "gap":
                gaps[name] = values > 0.5
            elif kind == "label":
                has_gap_label = name not in gaps and self.stored_data[name].isna().any()
                codes = np.rint(values).astype(int).clip(0, len(labels) - 1 + has_gap_label)
                codes[codes == len(labels)] = -1   # missing
                done[name] = pd.Series(pd.Categorical.from_codes(codes, categories=labels)).astype(dtype)
            else:
                # TabPFN can give a number far outside, for example a negative price. Keep the training range.
                known = pd.to_numeric(self.stored_data[name])
                values = np.clip(values, float(known.min()), float(known.max()))
                whole = pd.api.types.is_integer_dtype(dtype)
                done[name] = pd.Series(np.rint(values) if whole else values).astype(dtype)
        for name, missing in gaps.items():
            done[name] = done[name].mask(missing)
        for name in self._column_names:
            if name not in done:   # only one value
                done[name] = self.stored_data[name].iloc[[0] * n_samples].reset_index(drop=True)
        return pd.DataFrame({name: done[name] for name in self._column_names})

    def _rows_in_saved_model(self):
        if self.stored_data is not None:
            return "the full training table, because TabPFN reads the rows for each sample"

    def _train(self, train_data):
        pass

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------
    def _generate(self, n_samples: int, condition=None) -> pd.DataFrame:
        if self.model is None:
            raise RuntimeError("Model must be trained before generating samples")

        synthetic_array = np.empty((n_samples, 0))
        if self._plan:
            synthetic_array = self.model.generate_synthetic_data(
                n_samples,
                t=self.t,
                n_permutations=self.n_permutations,
            )
        # Handle torch tensor or numpy array output
        if isinstance(synthetic_array, torch.Tensor):
            synthetic_array = synthetic_array.cpu().numpy()

        synthetic_df = self._decode_columns(np.asarray(synthetic_array, dtype=float), n_samples)

        # Apply condition if provided
        if condition and isinstance(condition, dict):
            for col, val in condition.items():
                if col in synthetic_df.columns:
                    synthetic_df[col] = val

        return synthetic_df

    def _encode_for_tensor(self, df: pd.DataFrame) -> pd.DataFrame:
        encoded_df = df.copy()
        for col in encoded_df.columns:
            if not pd.api.types.is_numeric_dtype(encoded_df[col]):
                encoded_df[col] = label_codes(encoded_df[col], self.stored_data[col])
        return encoded_df

    def sample(self, n=None, return_dataframe=False):
        if n is None:
            n = len(self.stored_data) if self.stored_data is not None else 100

        synthetic_df = self._generate(int(n))
        if return_dataframe:
            return synthetic_df

        encoded_df = self._encode_for_tensor(synthetic_df)
        return torch.tensor(
            encoded_df.to_numpy(dtype=float, copy=False), dtype=torch.float32
        )

    def generate(self, n_samples, condition=None):
        synthetic_df = self._generate(int(n_samples), condition=condition)
        synthetic_encoded_df = self._encode_for_tensor(synthetic_df)
        self._last_generated_df = synthetic_df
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

        if self.stored_data is not None:
            return pd.DataFrame(tensor_samples.numpy(), columns=self._column_names)
        return pd.DataFrame(tensor_samples.numpy())

    # ------------------------------------------------------------------
    # Editing / Finetuning
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------
    def get_state(self):
        self._warn_saved_rows()
        return {
            "stored_data": self.stored_data,
            "column_names": self._column_names,
            "categorical_columns": self._categorical_columns,
            "t": self.t,
            "n_permutations": self.n_permutations,
            "model_version": self.model_version,
        }

    def load_state(self, checkpoint):
        self.stored_data = checkpoint["stored_data"]
        self._column_names = checkpoint["column_names"]
        self._categorical_columns = checkpoint["categorical_columns"]
        self.t = checkpoint["t"]
        self.n_permutations = checkpoint["n_permutations"]
        # Checkpoints from before #44 have no version. They get v2, because
        # the default weights of tabpfn need a license token.
        self.model_version = self._check_version(checkpoint.get("model_version", "v2"))
        # Re-train the model from stored data
        if self.stored_data is not None:
            self.train(self.stored_data)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _check_version(model_version: str) -> str:
        known = [v.value for v in ModelVersion]
        if model_version not in known:
            raise ValueError(
                f"model_version must be one of {known}, not {model_version!r}. "
                "Only v2 downloads without a license token."
            )
        return model_version

    def _resolve_device(self) -> str:
        if self._device_str != "auto":
            return self._device_str
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
