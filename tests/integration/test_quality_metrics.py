"""Record the quality of the output of each model (#45).

Each model trains on two real tables with the short settings of test_output_structure.py. The test
puts the result of stg.evaluate into the JUnit report, and scripts/quality_report.py shows it in the
summary of the CI run. **No number makes the test fail**: the lab decides the limits. The test fails
only if a model cannot train, sample, or give a table that the evaluation can read.

- insurance: the target ``charges`` is a number, so it gives R², RMSE and MAE. It has no rare labels.
- credit-g: the target is a class, so it gives AUC, F1 and accuracy. It has rare labels.

STG_QUALITY_SEEDS, for example "0,1,2", gives the seeds of the training and the sampling. The default is
"0". The seed does not change the split of the table. CI uses five seeds on main, because the R² of some models changes by 0.5 or more (#185).
"""

import json
import os
import platform
from pathlib import Path
from unittest import mock

import pandas as pd
import pytest
from test_output_structure import CONFIGS, fit_and_sample

DATA = Path(__file__).resolve().parent / "test_data"
TABLES = {
    "insurance": {"file": DATA / "sandbox_datasets" / "insurance.csv", "target": "charges",
                  "numbers": ["age", "bmi", "children", "charges"],
                  "labels": ["sex", "smoker", "region"]},
    # 10 of the 21 columns, with most of the rare labels, so that the slow models stay fast.
    "credit": {"file": DATA / "quality_datasets" / "credit-g.csv", "target": "class",
               "numbers": ["duration", "credit_amount", "age"],
               "labels": ["checking_status", "credit_history", "purpose", "savings_status",
                          "other_parties", "foreign_worker", "class"]},
}
TRAIN_SHARE, N_SAMPLES, SEED = 0.7, 1000, 0   # SEED is for the split of the table
SEEDS = [int(seed) for seed in (os.environ.get("STG_QUALITY_SEEDS") or "0").split(",")]
# These models have their own setting for the seed. Without it, some of them use a fixed seed.
SEED_SETTING = {"PATECTGAN": "seed", "TabDDPM": "seed", "TabDiff": "seed", "TabSyn": "seed",
                "CART": "random_state", "DPCART": "random_state", "SMOTE": "random_state",
                "ARF": "random_state", "NFlow": "random_state", "BayesianNetwork": "random_state"}


def _read(name):
    """(training rows, holdout rows, data_info) in the format of main.py: z-scores and label codes."""
    table = TABLES[name]
    if not table["file"].is_file():
        pytest.skip(f"no {table['file'].name}: run tests/integration/setup_sandbox_datasets.py")
    raw = pd.read_csv(table["file"], quotechar="'")
    raw = raw.sample(frac=1, random_state=SEED).reset_index(drop=True)
    n = int(TRAIN_SHARE * len(raw))
    out, info = pd.DataFrame(), {}
    for i, column in enumerate(c for c in raw.columns if c in table["numbers"] + table["labels"]):
        number = column in table["numbers"]
        kind, new = ("continuous", f"{column}_zscore") if number else ("categorical", f"{column}_classLabels")
        shares = []
        if number:   # the holdout must not change the scale
            out[new] = (raw[column] - raw[column][:n].mean()) / raw[column][:n].std()
        else:
            labels = sorted(raw[column][:n].unique())
            out[new] = pd.Categorical(raw[column], categories=labels).codes.astype(int)
            shares = [float((out[new][:n] == code).mean()) for code in range(len(labels))]
        info[column] = {"original_dtype": kind, "start_idx": i, "end_idx": i + 1,
                        "transformed_dtypes": {new: kind}, "empirical_dist": shares}
    data_info = {"transform_info": info, "encoded_width": out.shape[1]}
    return out[:n].reset_index(drop=True), out[n:].reset_index(drop=True), data_info


def _config(model, name, train, seed):
    """The settings of the structure test. Some of them name the columns of the table."""
    config = dict(CONFIGS[model])
    if model == "SMOTE":
        (config["target_column"],) = [c for c in train if c.rsplit("_", 1)[0] == TABLES[name]["target"]]
    elif model == "PATECTGAN":
        config.update(domain={c: (-4, 6) for c in train if c.endswith("_zscore")})
    if model in SEED_SETTING:
        config[SEED_SETTING[model]] = seed
    return config


def train_and_sample(model, name, seed, train, data_info, rows):
    config = _config(model, name, train, seed)
    if model != "GaussianCopula":
        return fit_and_sample(model, seed, config, train, data_info, rows)
    # Its library sets a fixed seed at the first sample, so each new model gives the same rows.
    base = pytest.importorskip("sdv.single_table.base")
    with mock.patch.object(base, "FIXED_RNG_SEED", base.FIXED_RNG_SEED + seed):
        return fit_and_sample(model, seed, config, train, data_info, rows)


def _cpu():
    """The same seed can give other numbers on another CPU type."""
    info = Path("/proc/cpuinfo")
    names = [x.split(":", 1)[1].strip() for x in info.read_text().splitlines() if x.startswith("model name")] if info.is_file() else []
    return names[0] if names else platform.machine()


# pytest gives this warning for its default report format, but the report has the property.
@pytest.mark.filterwarnings("ignore:record_property is incompatible")
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("name", list(TABLES))
@pytest.mark.parametrize("model", list(CONFIGS))
def test_record_the_quality(model, name, seed, record_property):
    from stg.evaluate import evaluate

    train, holdout, data_info = _read(name)
    samples = train_and_sample(model, name, seed, train, data_info, N_SAMPLES)
    result = evaluate(train, holdout, samples, data_info, TABLES[name]["target"])
    record_property("quality", json.dumps({"model": model, "table": name, "seed": seed, "cpu": _cpu(), **result}))
    assert result["rows"]["synthetic"] == N_SAMPLES
