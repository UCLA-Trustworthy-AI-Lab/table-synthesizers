"""Structural checks of synthetic output, and a check that it is better than noise (#45).

Each model trains on one small fixed table in the main.py input format
(z-scores and whole-number class labels), as main.py gives it: a DataFrame
for the models in DATAFRAME_MODELS, a DataLoader for the others. The test
then checks the output:

- the shape is (N, number of columns), with no NaN
- each categorical column has only real labels, and more than one class
- each numeric column is not constant, is not only whole numbers, has a
  sane spread, and stays near the real range
- the columns are nearer to the real columns than those of random noise. This
  looks at each column alone, so it does not find a lost relation between columns

A model that fails these checks gives wrong data, not only weak data. The
fidelity thresholds of #45 are a decision for the lab and are not here.
"""

import ast
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
N_ROWS, N_SAMPLES = 400, 200

# Small settings, so that each model trains in seconds.
CONFIGS = {
    "Identity": {},
    # With fewer epochs, or with early stopping, CTGAN, TVAE and NFlow are not better than noise.
    "CTGAN": {"epochs": 200, "batch_size": 100, "patience": 200},
    "TVAE": {"epochs": 200, "batch_size": 100, "patience": 200},
    # 400 rows are few. With a smaller epsilon, the noise puts more than 5% of a column in empty bins (#114).
    # Without a seed, the privacy noise is different in each run, and the test failed by chance in CI.
    "PATECTGAN": {"epochs": 100, "epsilon": 10.0, "seed": 0,
                  "domain": {f"{c}_zscore": (-4, 4)
                             for c in ("age", "bmi", "children", "charges")}},
    "CART": {"max_depth": 10},
    "DPCART": {"max_depth": 10, "epsilon_per_tree": 1.0, "random_state": 0},
    "SMOTE": {"k_neighbors": 5, "random_state": 42, "target_column": "charges_zscore"},
    # As for PATECTGAN: with epsilon 1 and 400 rows, 6% to 15% of a column was in empty bins (#134).
    "AIM": {"epsilon": 10.0, "delta": 1e-9},
    "GaussianCopula": {},
    "TabPFGen": {"n_sgld_steps": 2},
    "TabPFNUnsupervised": {"n_permutations": 1},
    "TabDDPM": {"steps": 100, "num_timesteps": 100},
    "TabSyn": {"epochs": 100},  # with fewer epochs, the numeric spread is still too small
    "TabDiff": {"epochs": 30},
    "AutoDiff": {"n_epochs": 10, "diff_n_epochs": 10, "batch_size": 32},
    "ARF": {"n_estimators": 10},
    "NFlow": {"epochs": 20, "batch_size": 64},
    "BayesianNetwork": {"max_parents": 3},
    "LTM_VAE": {"epochs": 2},
    # Not here: GREAT (about 5 minutes for 1 epoch) and CLLM (needs the paid OpenAI API).
}

# Known structural bugs. strict=True: the bug shows every time, so a fix makes
# the test pass and pytest reports it. strict=False: the bug depends on the
# random sampling.
KNOWN_BUGS = {}

CONTINUOUS = ["age", "bmi", "children", "charges"]
CATEGORICAL = ["sex", "smoker", "region"]
ORDER = ["age", "sex", "bmi", "children", "smoker", "region", "charges"]


def _table():
    """A fixed table like insurance.csv, in the main.py format, with its data_info."""
    rng = np.random.default_rng(0)
    raw = pd.DataFrame({
        "age": rng.uniform(18, 64, N_ROWS),
        "sex": rng.integers(0, 2, N_ROWS),
        "bmi": rng.normal(30, 6, N_ROWS),
        "children": np.clip(rng.poisson(1.1, N_ROWS), 0, 5),
        "smoker": (rng.random(N_ROWS) < 0.2).astype(int),
        "region": rng.integers(0, 4, N_ROWS),
    })
    raw["charges"] = 3000 + 250 * raw.age + 23000 * raw.smoker + rng.lognormal(7, 1, N_ROWS)
    out, info = pd.DataFrame(), {}
    for i, col in enumerate(ORDER):
        if col in CONTINUOUS:
            name = f"{col}_zscore"
            out[name] = (raw[col] - raw[col].mean()) / raw[col].std()
            info[col] = {"original_dtype": "continuous", "start_idx": i, "end_idx": i + 1,
                         "transformed_dtypes": {name: "continuous"}, "empirical_dist": []}
        else:
            name = f"{col}_classLabels"
            out[name] = raw[col].astype(int)
            dist = raw[col].value_counts(normalize=True).sort_index()
            info[col] = {"original_dtype": "categorical", "start_idx": i, "end_idx": i + 1,
                         "transformed_dtypes": {name: "categorical"},
                         "empirical_dist": [float(dist.get(k, 0.0)) for k in range(int(raw[col].max()) + 1)]}
    return out, {"transform_info": info, "encoded_width": len(ORDER)}


def _dataframe_models():
    """DATAFRAME_MODELS from main.py, read without running main.py."""
    tree = ast.parse((ROOT / "main.py").read_text())
    (names,) = [ast.literal_eval(node.value) for node in tree.body
                if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "DATAFRAME_MODELS"]
    return set(names)


def _params():
    for model in CONFIGS:
        marks = []
        if model in KNOWN_BUGS:
            reason, strict = KNOWN_BUGS[model]
            marks.append(pytest.mark.xfail(reason=reason, strict=strict))
        yield pytest.param(model, id=model, marks=marks)


def _structure_problems(real, syn):
    problems = []
    if syn.shape != (N_SAMPLES, real.shape[1]):
        return [f"shape {syn.shape}, expected {(N_SAMPLES, real.shape[1])}"]
    syn = syn.apply(pd.to_numeric, errors="coerce")
    if syn.isna().any().any():
        problems.append(f"{int(syn.isna().sum().sum())} NaN or non-numeric cells")
    for col in real.columns:
        x, r = syn[col].dropna(), real[col]
        if col.endswith("_classLabels"):
            invalid = float((~x.isin(set(r.unique()))).mean())
            if invalid:
                problems.append(f"{col}: {invalid:.0%} invalid labels")
            if x.nunique() < 2:
                problems.append(f"{col}: one class only")
            continue
        span = r.max() - r.min()
        far = float(((x < r.min() - 0.25 * span) | (x > r.max() + 0.25 * span)).mean())
        if x.nunique() < 2:
            problems.append(f"{col}: constant")
        elif r.nunique() > 20 and (x == x.round()).all():
            problems.append(f"{col}: whole numbers only")
        if far > 0.05:
            problems.append(f"{col}: {far:.0%} far outside the real range")
        if not 0.33 < x.std() / r.std() < 3:
            problems.append(f"{col}: std {x.std():.2f}, real {r.std():.2f}")
    return problems


def _distance(real, syn):
    """The mean distance of the columns: 0 is equal, 1 is no overlap.

    Kolmogorov-Smirnov for a numeric column, total variation for a categorical one.
    """
    distances = []
    for col in real.columns:
        # Round: a model returns float32, so 0.1 is not equal to the 0.1 of the real table.
        r, x = (np.sort(table[col].to_numpy(dtype=float).round(4)) for table in (real, syn))
        values = np.union1d(r, x)
        if col.endswith("_classLabels"):
            distances.append(sum(abs((r == v).mean() - (x == v).mean()) for v in values) / 2)
        else:
            distances.append(np.abs(np.searchsorted(r, values, "right") / len(r)
                                    - np.searchsorted(x, values, "right") / len(x)).max())
    return float(np.mean(distances))


def _noise(real, rng):
    """A table with a valid structure and no information: each value of the real range is equally probable."""
    return pd.DataFrame({
        col: rng.choice(real[col].unique(), N_SAMPLES) if col.endswith("_classLabels")
        else rng.uniform(real[col].min(), real[col].max(), N_SAMPLES) for col in real.columns})


def _fidelity_problems(real, syn):
    rng = np.random.default_rng(0)
    limit = min(_distance(real, _noise(real, rng)) for _ in range(100))
    distance = _distance(real, syn)
    return [] if distance < limit else [f"not better than noise: distance {distance:.3f}, noise {limit:.3f} or more"]


def test_noise_has_a_valid_structure_but_fails():
    real, _ = _table()
    noise = _noise(real, np.random.default_rng(1))
    assert _structure_problems(real, noise) == []
    assert _fidelity_problems(real, noise) != []


def test_real_rows_are_better_than_noise():
    real, _ = _table()
    rows = real.sample(N_SAMPLES, replace=True, random_state=0).astype(np.float32)
    assert _distance(real, real.astype(np.float32)) == 0
    assert _fidelity_problems(real, rows) == []


@pytest.mark.parametrize("model", list(_params()))
def test_output_has_a_valid_structure(model):
    _check_structure(model, seed=0)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_patectgan_keeps_the_numeric_spread(seed):
    """Numeric columns collapsed to one value after about 100 steps, for each seed (#113)."""
    _check_structure("PATECTGAN", seed, {**CONFIGS["PATECTGAN"], "seed": seed})


def test_patectgan_finds_the_ranges_with_a_larger_budget():
    """Without the public ranges, the model finds them with a part of the budget (#114)."""
    _check_structure("PATECTGAN", 1, {"epochs": 100, "epsilon": 20.0, "seed": 1})


@pytest.mark.parametrize("seed", [1, 10])  # both failed on a CPU when the votes had all the weight
def test_patectgan_keeps_the_numeric_spread_without_noise_on_the_votes(seed):
    """The votes then control the student. This is the other case where the columns collapsed (#114)."""
    _check_structure("PATECTGAN", seed, {**CONFIGS["PATECTGAN"], "epsilon": 1e6, "epochs": 300, "seed": seed})


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_autodiff_keeps_the_spread_and_the_classes(seed):
    """One epoch was one batch, so the numbers shrank and small classes disappeared (#89)."""
    _check_structure("AutoDiff", seed, {"n_epochs": 30, "diff_n_epochs": 30, "batch_size": 32})


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_tabddpm_keeps_the_numeric_spread(seed):
    """A numeric target was 0 in each row, and the other numbers exploded (#80)."""
    _check_structure("TabDDPM", seed, {"steps": 1000, "num_timesteps": 1000, "seed": seed})


# Not 0.1: with 400 rows, that much noise hides the data, as differential privacy must do (#122).
@pytest.mark.parametrize("epsilon_per_tree", [1.0, 3.0, 10.0])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_dpcart_gives_samples_not_averages(seed, epsilon_per_tree):
    """A pruned tree gave the average of the column in each row, also for the class labels (#86)."""
    _check_structure("DPCART", seed, {"max_depth": 10, "epsilon_per_tree": epsilon_per_tree, "random_state": seed})


def fit_and_sample(model, seed, config, real, data_info, rows):
    """Train on ``real`` as main.py does, and return the samples as a table."""
    from stg.tableSynthesizer import DEFAULT_MODELS, TableSynthesizer

    if model not in DEFAULT_MODELS:
        pytest.skip(f"{model} is not installed in this environment")
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)  # AutoDiff selects its batches with it
    try:
        synthesizer = TableSynthesizer(model, dict(config), data_info)
    except ImportError as exc:
        pytest.skip(f"{model}: {exc}")
    if model.lower() in _dataframe_models():
        synthesizer.fit(real.copy())
    else:
        synthesizer.fit(DataLoader(torch.tensor(real.values, dtype=torch.float32), batch_size=32, shuffle=True))
    out = synthesizer.sample(n=rows)
    if isinstance(out, torch.Tensor):
        out = out.detach().cpu().numpy()
    return pd.DataFrame(np.asarray(out) if not isinstance(out, pd.DataFrame) else out.values,
                        columns=real.columns)


def _check_structure(model, seed, config=None):
    real, data_info = _table()
    syn = fit_and_sample(model, seed, config or CONFIGS[model], real, data_info, N_SAMPLES)
    assert (_structure_problems(real, syn) or _fidelity_problems(real, syn)) == []
