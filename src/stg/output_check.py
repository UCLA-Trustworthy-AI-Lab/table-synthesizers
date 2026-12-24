"""Find a broken synthetic table.

``reference`` keeps a few facts of the training table: the labels, the largest class
share and the standard deviation. ``check`` compares samples with them. The checks find
output that is broken, for example a label that does not exist, or a constant column.
They do not measure quality or privacy.
"""

import numpy as np
import pandas as pd

NOTE = "These checks find broken output. They do not measure quality or privacy."
MIN_ROWS = 1000                 # fewer rows: no distribution checks
MIN_SPREAD, MAX_SPREAD = 0.1, 10.0  # standard deviation, compared with the training table
MAX_TOP_SHARE = 0.95            # a rarer class can be absent from good samples


def _kinds(columns, data_info):
    kinds = {}
    for info in data_info["transform_info"].values():
        kinds.update(info["transformed_dtypes"])
    return {c: "categorical" if kinds.get(c) == "categorical" else "continuous" for c in columns}


def _labels(series):
    """The labels as text. 1, 1.0 and float32 1.0 are the same label."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float).round(4).map(lambda v: "missing" if np.isnan(v) else repr(v))
    return series.map(lambda v: "missing" if pd.isna(v) else str(v))


def reference(table, data_info):
    """The facts of the training table that ``check`` needs. The result can be written as JSON."""
    columns = {}
    for name, kind in _kinds(table.columns, data_info).items():
        if kind == "categorical":
            share = _labels(table[name]).value_counts(normalize=True)
            columns[name] = {"kind": kind, "labels": sorted(share.index), "top_share": float(share.iloc[0])}
        else:
            columns[name] = {"kind": kind, "std": float(table[name].astype(float).std(ddof=0))}
    return {"columns": columns}


def _check_categorical(values, facts, enough):
    labels = _labels(values)
    invalid = int((~labels.isin(facts["labels"])).sum())
    if invalid:
        # Do not print the value: it can be sensitive.
        yield "invalid_label", f"{invalid} of {len(values)} values are not labels of the training input"
    if enough and labels.nunique() == 1 and facts["top_share"] < MAX_TOP_SHARE:
        yield "one_class", f"one class only; the largest class of the training input has {facts['top_share']:.0%}"


def _check_continuous(values, facts, enough):
    numbers = pd.to_numeric(values, errors="coerce").astype(float)
    bad = int((~np.isfinite(numbers)).sum())
    if bad:
        yield "not_finite", f"{bad} of {len(values)} values are missing or infinite"
    elif enough and facts["std"] > 0:
        ratio = float(numbers.std(ddof=0)) / facts["std"]
        if not MIN_SPREAD <= ratio <= MAX_SPREAD:
            yield "spread", f"the standard deviation is {ratio:.3g} times the value of the training input"


def check(samples, facts, requested):
    """Compare samples with the reference. ``failures`` is empty if no check failed."""
    enough = len(samples) >= MIN_ROWS
    failures = []
    if len(samples) != requested:
        failures.append({"column": None, "check": "row_count",
                         "detail": f"{len(samples)} rows, {requested} requested"})
    if list(samples.columns) != list(facts["columns"]):
        failures.append({"column": None, "check": "column_names",
                         "detail": "the columns are not the columns of the training input"})
    else:
        for name, column in facts["columns"].items():
            run = _check_categorical if column["kind"] == "categorical" else _check_continuous
            failures += [{"column": name, "check": c, "detail": d} for c, d in run(samples[name], column, enough)]
    return {"failures": failures, "note": NOTE,
            "distribution_checks": "done" if enough else f"not done: fewer than {MIN_ROWS} rows"}
