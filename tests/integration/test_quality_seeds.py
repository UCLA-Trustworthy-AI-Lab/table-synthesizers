"""A new seed must change the samples of test_quality_metrics.py (#185).

Some models have a fixed seed in their own settings. With it, each seed of the quality test gives the
same numbers, and the range in docs/MODEL_STATUS.md is zero. These tests are not in
test_quality_metrics.py, because CI runs that file one time for each seed.
"""
import json
from pathlib import Path

import pytest
import test_quality_metrics as quality

DEFAULTS = Path(quality.__file__).resolve().parents[2] / "src" / "stg" / "default_configs"


@pytest.mark.parametrize("model", list(quality.CONFIGS))
def test_no_fixed_seed_stays_in_the_settings(model):
    train, _, _ = quality._read("insurance")
    path = DEFAULTS / f"default_{model}.json"
    settings = {**(json.loads(path.read_text()) if path.is_file() else {}), **quality._config(model, "insurance", train, 3)}
    assert {settings[k] for k in ("seed", "random_state") if settings.get(k) is not None} <= {3}


@pytest.mark.parametrize("model", ["CART", "DPCART", "SMOTE", "TabDDPM", "ARF", "BayesianNetwork"])   # the fast ones
def test_the_seed_changes_the_samples(model):
    train, _, info = quality._read("insurance")
    first, again, other = (quality.fit_and_sample(model, seed, quality._config(model, "insurance", train, seed), train, info, 200)
                           for seed in (0, 0, 1))
    assert first.equals(again)
    assert not first.equals(other)
