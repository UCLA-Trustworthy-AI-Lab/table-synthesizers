"""Facts about the columns of a table for the models with differential privacy (#122, #114).

DPCART and PATECTGAN use the same rules: ``domain`` and ``missing_columns`` give public
facts. A fact that comes from the data gives a warning, or costs a part of the budget.
"""
import inspect
import math
import warnings
from dataclasses import fields

import numpy as np
import pandas as pd

from .base import BaseSynthesizer
from .training import TrainingSettings
from .DPCART.dpcart import Bins, Categories, private_range

# Keys that a caller can pass and a private model does not use: the arguments of
# BaseSynthesizer, the shared training settings, and the descriptive keys of
# default_configs/*.json and of a run config.
SHARED_SETTINGS = (
    set(inspect.signature(BaseSynthesizer.__init__).parameters) - {"self", "kwargs"}
    | {f.name for f in fields(TrainingSettings)}
    | {"model_type", "description", "speedup", "quality", "backend", "N"}
)


def warn_privacy(model, text):
    """Warn and also print: some modules of stg turn all warnings off."""
    print(f"{model} warning: {text}")
    warnings.warn(f"{model}: {text}", stacklevel=3)


def public_dtype(dtype, domain):
    """The dtype without facts from the data: a category dtype holds the categories that occur in the data."""
    if isinstance(dtype, pd.CategoricalDtype):
        return pd.CategoricalDtype(domain.values, dtype.ordered)
    return dtype


def domain_in_table_units(config, transformers):
    """A copy of the config, where a range in `domain` with the original name of a column has z-scores.

    ``{"age": (0, 120)}`` becomes ``{"age_zscore": (low, high)}``. A name of the table stays as it is.
    Keep the config of the caller for the records: both ranges together give the exact mean and
    standard deviation.

    :param transformers: ``transformers_parameters`` of checkpoint.json.
    """
    domain = config.get("domain")
    if not isinstance(domain, dict):
        return dict(config)
    table = {name + suffix for name, info in transformers.items() for suffix in info["transformed_surfixes"]}
    converted = {}
    for name, limits in domain.items():
        if name in table or name not in transformers:   # the model refuses an unknown name
            new = name
        else:
            new, limits = _z_scores(name, limits, transformers[name])
        if new in converted:
            raise ValueError(f"domain gives the range of {new!r} two times")
        converted[new] = limits
    return {**config, "domain": converted}


def _z_scores(name, limits, info):
    names = [name + suffix for suffix in info["transformed_surfixes"]]
    scale = info.get("transformer_parameters", {})
    mean, std = scale.get("mean_"), scale.get("std_")
    if names != [f"{name}_zscore"] or mean is None or not (std and math.isfinite(std)):
        raise ValueError(f"domain of {name!r} cannot use the original units, because checkpoint.json has no mean "
                         f"and standard deviation for it. Use the names and the units of the table: {names}")
    pair = isinstance(limits, (list, tuple)) and len(limits) == 2
    if not (pair and all(isinstance(v, (int, float)) and math.isfinite(v) for v in limits) and limits[0] <= limits[1]):
        raise ValueError(f"domain of {name!r} must be (low, high), got {limits}")
    return names[0], tuple((v - mean) / std for v in limits)


class PrivateColumnsMixin:
    """Needs self.domain (a dict) and self.missing_columns (a list or None)."""

    def _warn(self, text):
        warn_privacy(type(self).__name__.replace("Synthesizer", ""), text)

    def _check_epsilon(self, name, value):
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be a positive number, got {value}")
        return float(value)

    def _keep_public_data_info(self):
        """Keep only the names, types and positions of the columns. data_info also has the exact share of each class."""
        if self.data_info:
            self.data_info = {"transform_info": {
                name: {key: info[key] for key in ("original_dtype", "start_idx", "end_idx") if key in info}
                | {"transformed_dtypes": dict(info.get("transformed_dtypes", {}))}
                for name, info in self.data_info.get("transform_info", {}).items()}}

    def _report_budget(self, budget):
        """Print the budget. With a seed there is no guarantee, so say that."""
        if self._seed is None and getattr(self, "random_state", None) is None:
            print(f"{type(self).__name__.replace('Synthesizer', '')}: total privacy budget {budget}")
        else:
            print(f"{type(self).__name__.replace('Synthesizer', '')}: noise level {budget}, but NO privacy guarantee")
            self._warn("random_state or seed is set. A person who knows it can remove the noise, and the "
                       "saved model contains it. Use a seed only for tests.")

    def _check_settings(self, train_data):
        for setting, names in (("domain", self.domain), ("missing_columns", self.missing_columns or [])):
            unknown = sorted(set(names) - set(train_data.columns), key=str)
            if unknown:
                raise ValueError(f"{setting} names columns that are not in the data: {unknown}")

    def _private_categorical_columns(self, df):
        """The categorical columns, with a warning for each fact that comes from the data."""
        columns = list(df.columns)
        declared = set(self._find_categorical_columns(df))
        # A boolean column has the public values False and True.
        categorical = [c for c in columns if c in declared or pd.api.types.is_bool_dtype(df[c].dtype)]
        from_data = [c for c in categorical if c not in self.domain
                     and not pd.api.types.is_bool_dtype(df[c].dtype)]
        if from_data:
            self._warn(f"the categories of {from_data} come from the data, and the privacy "
                          "guarantee does not cover them. Give them in `domain` if they are secret.")

        if self.missing_columns is None:
            self._warn("which columns have missing values comes from the data, and the privacy "
                          "guarantee does not cover it. Give the list in `missing_columns`.")
        return categorical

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
                self._warn(f"the noise hides the range of {series.name!r}, so its values can be "
                              "far too large or too small. Give the range in `domain`, use more rows, or "
                              "use a larger epsilon.")
            if integer:
                low, high = math.ceil(low), max(math.ceil(low), math.ceil(high) - 1)  # high is not in the range
        domain = Bins(low, high, integer, self._can_be_missing(series.name, np.isnan(values)))
        return domain, domain.encode(values), epsilon
