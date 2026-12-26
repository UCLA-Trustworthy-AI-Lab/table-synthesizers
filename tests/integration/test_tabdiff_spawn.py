"""TabDiff must train where Python starts new processes with spawn, as on macOS (#124)."""
import os

import numpy as np
import pandas as pd
import pytest

from stg.tableSynthesizer import DEFAULT_MODELS, TableSynthesizer

pytestmark = pytest.mark.skipif("TabDiff" not in DEFAULT_MODELS, reason="TabDiff is not installed")


def _train_and_sample(columns):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=200), "count": rng.integers(0, 50, 200),
                       "label": rng.choice(["a", "b"], 200), "y": rng.normal(size=200)})[columns]
    model = TableSynthesizer("TabDiff", {"epochs": 2, "seed": 0}).model
    try:
        model.train(df)
        return model.sample(20, return_dataframe=True)
    finally:
        model.cleanup()


# Without a column type, the dataset had a lambda, which spawn cannot send to a new process.
@pytest.mark.parametrize("columns", [["x", "label", "y"], ["x", "count", "y"]], ids=["no-integers", "no-text"])
def test_tabdiff_trains_with_spawn_and_gives_the_same_samples(tmp_path, monkeypatch, columns):
    expected = _train_and_sample(columns)
    # Python runs this file at the start of each process, so the training subprocess uses spawn.
    (tmp_path / "sitecustomize.py").write_text(
        "import multiprocessing\nmultiprocessing.set_start_method('spawn', force=True)\n")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(tmp_path), os.environ.get("PYTHONPATH", "")]))
    pd.testing.assert_frame_equal(_train_and_sample(columns), expected)
