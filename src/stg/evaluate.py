"""Compare the synthetic table of a finished run with the real data (#60, step 4).

It writes ``metrics/eval.json`` into the run folder: numbers only, no pass or fail. The lab
decides the limits (#45). Set STG_TASK=eval for main.py, and:

    STG_EVAL_RUN           the run folder (it has manifest.json)
    TRANSFORMED_DATA_PATH  the input folder of the training run
    EVAL_DATA_URI          a CSV of real rows that the training did not use, with the columns of
                           transform_output.csv. Make it with the transformer of the training table.
    STG_EVAL_TARGET        optional: the column to predict (the original name), for the utility

All numbers are in the units of the transformed table, for example z-scores.
"""

import hashlib
import io
import itertools
import json
import logging
import os
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import sample_file, storage
from .output_check import _kinds
from .run_seed import PRIVATE_MODELS

logger = logging.getLogger(__name__)
SEED = 0
MAX_FIT_ROWS = 20000       # rows to train each model of the utility
MAX_DISTANCE_ROWS = 5000   # rows of each table for the nearest neighbors
MAX_LABELS = 20            # a column with more labels is not in the correlation difference
RARE_SHARE = (0.005, 0.05) # a label with a share from 0.5% to less than 5% of the training rows is rare
MIN_LABEL_ROWS = 20        # a label with fewer training rows can be absent by chance
MIN_CORRELATION, MIN_ASSOCIATION = 0.5, 0.3   # the SDMetrics report ignores pairs with a weaker relation
EVAL_FILE = "metrics/eval.json"
NOTE = ("These numbers use the real data. They are not differentially private, also for a model with a "
        "privacy guarantee. They do not prove that the synthetic table is private or good.")


def _numbers(table):
    """float32, then rounded: a model returns float32, and a CSV file has more digits."""
    out = table.apply(pd.to_numeric, errors="coerce").astype(np.float32).astype(float).round(4)
    return out.replace([np.inf, -np.inf], np.nan) + 0.0   # -0.0 becomes 0.0


def _value(number):
    number = float(number)
    return round(number, 6) if np.isfinite(number) else None


def _sample(table, rows):
    return table if len(table) <= rows else table.sample(rows, random_state=SEED)


# ---- fidelity --------------------------------------------------------------

def _column_distance(real, syn, categorical):
    """0 is equal, 1 is no overlap: total variation or Kolmogorov-Smirnov."""
    real, syn = np.sort(real.dropna()), np.sort(syn.dropna())
    if not len(real) or not len(syn):
        return None
    values = np.union1d(real, syn)
    below = [np.searchsorted(x, values, "right") / len(x) for x in (real, syn)]
    if categorical:
        shares = [np.diff(b, prepend=0.0) for b in below]
        return _value(np.abs(shares[0] - shares[1]).sum() / 2)
    return _value(np.abs(below[0] - below[1]).max())


def _correlation(table, labels, kinds):
    parts = []
    for name, kind in kinds.items():
        if kind != "categorical":
            parts.append(table[name].to_numpy())
        elif len(labels[name]) <= MAX_LABELS:
            parts += [(table[name] == label).to_numpy(dtype=float) for label in labels[name]]
    with np.errstate(invalid="ignore", divide="ignore"):
        # A constant column has no correlation. 0 makes a lost relation visible.
        return np.nan_to_num(np.atleast_2d(np.corrcoef(parts))) if parts else np.zeros((0, 0))


def _similarity_score(real, syn, kinds):
    """The parts of the SDMetrics quality score, but with the same groups of numbers for both tables.

    For a pair of a label and a number, the QualityReport of SDMetrics cuts the numbers of each table into
    10 groups from its own minimum to its own maximum. One extreme row then moves all the groups: it
    changed the score of a good table from 0.88 to 0.59. Here the real table gives the groups.
    A pair of two numbers still uses the Pearson correlation, which one extreme row can also change.
    """
    from sdmetrics.column_pairs import ContingencySimilarity, CorrelationSimilarity
    from sdmetrics.single_column import KSComplement, TVComplement

    def score(metric, columns, **options):
        try:
            return metric.compute(real[columns], syn[columns], **options)
        except Exception:   # for example a constant column: the report also leaves it out
            return np.nan

    labels = [c for c, k in kinds.items() if k == "categorical"]
    shapes = [score(TVComplement if c in labels else KSComplement, c) for c in kinds]
    pairs = []
    for pair in map(list, itertools.combinations(kinds, 2)):
        numbers = [c for c in pair if c not in labels]
        if len(numbers) == 2:
            pairs.append(score(CorrelationSimilarity, pair, real_correlation_threshold=MIN_CORRELATION))
        else:
            pairs.append(score(ContingencySimilarity, pair, continuous_column_names=numbers,
                               real_association_threshold=MIN_ASSOCIATION))
    # A pair with a weak relation in the real table is NaN, and does not count.
    return _value(pd.Series([pd.Series(x, dtype=float).mean() for x in (shapes, pairs)]).mean())


def fidelity(real, syn, kinds):
    columns = {c: _column_distance(real[c], syn[c], k == "categorical") for c, k in kinds.items()}
    known = [v for v in columns.values() if v is not None]
    labels = {c: np.unique(real[c].dropna()) for c, k in kinds.items() if k == "categorical"}
    keep = [t.dropna() for t in (real, syn)]
    out = {"column_distance": columns, "column_distance_mean": _value(np.mean(known)) if known else None,
           "correlation_difference_mean": None, "similarity_score": None}
    if min(map(len, keep)) >= 2:
        a, b = (_correlation(t, labels, kinds) for t in keep)
        upper = np.triu_indices(len(a), 1)
        if len(upper[0]):
            out["correlation_difference_mean"] = _value(np.abs(a - b)[upper].mean())
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out["similarity_score"] = _similarity_score(real, syn, kinds)
    except Exception as error:   # a number less, not a failed evaluation
        out["sdmetrics_reason"] = type(error).__name__
    out["sdmetrics_quality_score"] = out["similarity_score"]   # the old name, for programs that read it (#185)
    return out


def outside_range(train, holdout, syn, kinds):
    """Numbers below the minimum or above the maximum of the training rows, for example a negative price.

    ``furthest`` is the largest distance to the range, in units of the range: 0.5 is half of the range.
    Other real rows can also be outside, so the holdout is the reference.
    """
    names = [c for c, k in kinds.items() if k != "categorical"]
    low, high = train[names].min(), train[names].max()
    width = (high - low).replace(0, 1.0)
    out = {"columns": {}, "rows_share": None, "furthest": None, "rows_share_holdout": None, "furthest_holdout": None}
    if not names:
        return out
    for table, end in ((syn, ""), (holdout, "_holdout")):
        distance = np.maximum(low - table[names], table[names] - high).clip(lower=0).fillna(0) / width
        out["rows_share" + end] = _value((distance > 0).any(axis=1).mean())
        out["furthest" + end] = _value(distance.to_numpy().max())
        if table is syn:
            out["columns"] = {c: int((distance[c] > 0).sum()) for c in names}
    return out


def rare_labels(train, holdout, syn, kinds):
    """Does the synthetic table keep the rare labels? 1 is best for ``kept_share``, and 0 is the worst.

    A label counts at most with its share in the training: too many of one label do not hide a lost one.

    The other numbers do not show a lost rare label (#45). The result has only counts and shares,
    because a rare label can identify a person.
    """
    rare = enough = lost = 0
    real = {"syn": 0.0, "holdout": 0.0}
    kept = dict(real)
    for name in (c for c, k in kinds.items() if k == "categorical"):
        rows = train[name].value_counts()
        shares = train[name].value_counts(normalize=True)
        found = {key: table[name].value_counts(normalize=True).reindex(shares.index).fillna(0)
                 for key, table in (("syn", syn), ("holdout", holdout))}
        is_rare = (shares >= RARE_SHARE[0]) & (shares < RARE_SHARE[1])
        rare += int(is_rare.sum())
        for key in kept:
            real[key] += shares[is_rare].sum()
            kept[key] += np.minimum(found[key], shares)[is_rare].sum()
        enough += int((rows >= MIN_LABEL_ROWS).sum())
        lost += int(((rows >= MIN_LABEL_ROWS) & (found["syn"] == 0)).sum())
    return {"rare_labels": rare, "kept_share": _value(kept["syn"] / real["syn"]) if rare else None,
            "kept_share_holdout": _value(kept["holdout"] / real["holdout"]) if rare else None,
            "labels_with_enough_rows": enough, "lost_labels": lost}


# ---- utility ---------------------------------------------------------------

def _classification(model, x, y):
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

    guess, share = model.predict(x), model.predict_proba(x)
    precision, recall, f1, _ = precision_recall_fscore_support(y, guess, average="macro", zero_division=0)
    out = {"accuracy": _value(accuracy_score(y, guess)), "precision_macro": _value(precision),
           "recall_macro": _value(recall), "f1_macro": _value(f1), "roc_auc_macro": None}
    known, classes = list(model.classes_), np.unique(y)
    if len(classes) > 1 and set(classes) <= set(known):
        out["roc_auc_macro"] = _value(np.mean([roc_auc_score(y == c, share[:, known.index(c)]) for c in classes]))
    else:
        out["roc_auc_reason"] = "the holdout has one class, or a class that the training rows do not have"
    return out


def _regression(model, x, y):
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    guess = model.predict(x)
    mse = mean_squared_error(y, guess)
    return {"rmse": _value(np.sqrt(mse)), "mse": _value(mse), "mae": _value(mean_absolute_error(y, guess)),
            "r2": _value(r2_score(y, guess)) if len(y) > 1 else None}


def utility(train, holdout, syn, kinds, target):
    """Train on synthetic (tstr) or real rows (trtr), and test both on the holdout."""
    from sklearn.dummy import DummyClassifier, DummyRegressor
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

    classify = kinds[target] == "categorical"
    tables = {"tstr": syn.dropna(), "trtr": train.dropna()}
    rows = min(MAX_FIT_ROWS, *map(len, tables.values()))
    test = holdout.dropna()
    out = {"task": "classification" if classify else "regression", "target": target,
           "fit_rows": rows, "test_rows": len(test)}
    features = [c for c in kinds if c != target]
    if not features or not len(test):
        return {**out, "reason": "no feature column or no complete holdout row"}
    tables["baseline"] = tables["trtr"]   # it ignores the features
    score = _classification if classify else _regression
    for name, table in tables.items():
        if not rows:
            out[name] = {"reason": "no complete row"}
            continue
        table = table.sample(rows, random_state=SEED)
        if classify and table[target].nunique() < 2:
            out[name] = {"reason": "the target has one class only"}
            continue
        if name == "baseline":
            model = DummyClassifier(strategy="most_frequent") if classify else DummyRegressor()
        else:
            kind = RandomForestClassifier if classify else RandomForestRegressor
            model = kind(n_estimators=100, random_state=SEED)
        # The labels are numbers such as 1.0. As text, scikit-learn takes them as classes.
        y, y_test = (t[target].map(repr).to_numpy() if classify else t[target].to_numpy() for t in (table, test))
        model.fit(table[features].to_numpy(), y)
        out[name] = score(model, test[features].to_numpy(), y_test)
    return out


# ---- privacy ---------------------------------------------------------------

def _space(tables, reference, kinds):
    """Numbers in units of the training spread. Two different labels have the distance 1."""
    parts = [[] for _ in tables]
    for name, kind in kinds.items():
        if kind == "categorical":
            for label in np.unique(pd.concat([t[name] for t in tables])):
                for part, table in zip(parts, tables):
                    part.append((table[name] == label).to_numpy(dtype=float) / np.sqrt(2))
        else:
            spread = float(reference[name].std(ddof=0)) or 1.0
            for part, table in zip(parts, tables):
                part.append(table[name].to_numpy() / spread)
    return [np.column_stack(part) for part in parts]


def _copies(table, train_rows):
    return _value(np.mean([row in train_rows for row in table.itertuples(index=False, name=None)]))


def privacy(train, holdout, syn, kinds):
    """Each number has a reference: the holdout rows were not in the training."""
    from sklearn.neighbors import NearestNeighbors

    train, holdout, syn = (t.dropna() for t in (train, holdout, syn))
    if min(len(train), len(holdout), len(syn)) < 2:
        return {"reason": "fewer than 2 complete rows in a table"}
    rows = set(train.itertuples(index=False, name=None))
    # Equal numbers of rows: a larger table has nearer neighbors by chance.
    n = min(MAX_DISTANCE_ROWS, len(train), len(holdout))
    near = [train.sample(n, random_state=SEED), holdout.sample(n, random_state=SEED), _sample(syn, MAX_DISTANCE_ROWS)]
    a, b, s = _space(near, train, kinds)
    to_train, to_holdout = NearestNeighbors(n_neighbors=2).fit(a), NearestNeighbors(n_neighbors=1).fit(b)
    d_train, d_holdout = to_train.kneighbors(s)[0], to_holdout.kneighbors(s)[0][:, 0]
    closer = np.where(np.isclose(d_train[:, 0], d_holdout), 0.5, d_train[:, 0] < d_holdout)

    def ratio(d):
        return _value(np.median(np.divide(d[:, 0], d[:, 1], out=np.ones(len(d)), where=d[:, 1] > 0)))

    d_reference = to_train.kneighbors(b)[0]
    return {"exact_copy_rate": _copies(syn, rows), "exact_copy_rate_holdout": _copies(holdout, rows),
            "closer_to_train_share": _value(closer.mean()), "closer_to_train_share_expected": 0.5,
            "distance_to_train_median": _value(np.median(d_train[:, 0])),
            "distance_to_train_median_holdout": _value(np.median(d_reference[:, 0])),
            "nndr_median": ratio(d_train), "nndr_median_holdout": ratio(d_reference),
            "neighbor_rows": n, "synthetic_rows": len(s)}


# ---- one evaluation --------------------------------------------------------

def _target_column(target, data_info):
    info = data_info["transform_info"].get(target)
    if info is None:
        raise ValueError(f"STG_EVAL_TARGET names the column {target!r}, but data_info.json does not have it.")
    names = list(info["transformed_dtypes"])
    if len(names) != 1:
        raise ValueError(f"The target {target!r} has {len(names)} transformed columns. The evaluation needs 1.")
    return names[0]


def evaluate(train, holdout, synthetic, data_info, target=None):
    """All tables have the columns of transform_output.csv. Returns a dict that JSON can hold."""
    for name, table in (("holdout", holdout), ("synthetic", synthetic)):
        if list(table.columns) != list(train.columns):
            raise ValueError(f"The columns of the {name} table are not those of transform_output.csv.")
        if table.empty:
            raise ValueError(f"The {name} table has no rows.")
    column = _target_column(target, data_info) if target else None
    kinds = _kinds(train.columns, data_info)
    train, holdout, synthetic = map(_numbers, (train, holdout, synthetic))
    return {"rows": {"train": len(train), "holdout": len(holdout), "synthetic": len(synthetic)},
            "rows_with_missing_values": {"train": int(train.isna().any(axis=1).sum()),
                                         "holdout": int(holdout.isna().any(axis=1).sum()),
                                         "synthetic": int(synthetic.isna().any(axis=1).sum())},
            "fidelity": fidelity(holdout, synthetic, kinds),
            # The same distance between real rows and real rows: a synthetic table is not better than this.
            "fidelity_of_the_training_rows": fidelity(holdout, train, kinds),
            "outside_range": outside_range(train, holdout, synthetic, kinds),
            "rare_labels": rare_labels(train, holdout, synthetic, kinds),
            "utility": utility(train, holdout, synthetic, kinds, column) if column else None,
            "privacy": privacy(train, holdout, synthetic, kinds)}


def _read(uri, files, name, expected=None):
    if not storage.exists(uri):
        raise FileNotFoundError(f"{name} not found at {uri}")
    data = storage.read_bytes(uri)
    digest = hashlib.sha256(data).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError(f"{name} at {uri} is not the file of this run: the SHA-256 is not that of manifest.json.")
    files[name] = {"uri": uri, "sha256": digest, "bytes": len(data)}
    return data


def run(env=None):
    """Read the files, check that they belong to the run, and write metrics/eval.json one time."""
    env = os.environ if env is None else env
    names = ("STG_EVAL_RUN", "TRANSFORMED_DATA_PATH", "EVAL_DATA_URI")
    missing = [n for n in names if not env.get(n)]
    if missing:
        raise ValueError(f"STG_TASK=eval needs {', '.join(missing)}.")
    run_dir, data_dir, holdout_uri = (env[n] for n in names)
    for location in (run_dir, data_dir, holdout_uri):
        storage.check_allowed(location)
    out = storage.join(run_dir, EVAL_FILE)
    if storage.exists(out):
        raise storage.StorageError(f"{out} already exists. An evaluation never overwrites a file.")
    files = {}
    # A run with no manifest is not complete.
    manifest = json.loads(_read(storage.join(run_dir, "manifest.json"), files, "manifest.json"))
    inputs, outputs = manifest["inputs"], manifest["outputs"]
    samples = manifest.get("synthetic_data", "synthetic_data.csv")   # the name of an earlier version
    syn = _read(storage.join(run_dir, samples), files, samples, outputs[samples]["sha256"])
    train, info = (_read(storage.join(data_dir, n), files, n, inputs[n]["sha256"])
                   for n in ("transform_output.csv", "data_info.json"))
    holdout = _read(holdout_uri, files, "holdout")
    if files["holdout"]["sha256"] == files["transform_output.csv"]["sha256"]:
        raise ValueError("EVAL_DATA_URI is the training table. Give real rows that the training did not use.")
    tables = [*(pd.read_csv(io.BytesIO(data)) for data in (train, holdout)), sample_file.from_bytes(syn, samples)]
    result = {"run_id": manifest["run_id"], "model": manifest["model"], "note": NOTE,
              "model_has_privacy_guarantee": manifest["model"] in PRIVATE_MODELS, "seed": SEED,
              "evaluated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "image": env.get("STG_IMAGE"), "files": files,
              **evaluate(*tables, json.loads(info), env.get("STG_EVAL_TARGET") or None)}
    storage.write_text(out, json.dumps(result, indent=2, allow_nan=False))
    logger.info("Evaluation written to %s", out)
    return result
