"""Characterization: the early stop of CTGAN and TVAE must not change in the refactor."""

import math

import pytest

from stg.run_metrics import Recorder


def _old_stop_epoch(values, patience, min_epochs, epochs):
    """The rule that CTGAN and TVAE used before the refactor, copied as it was."""
    best, bad = float("inf"), 0
    for i, value in enumerate(values):
        if value < best:
            best, bad = value, 0
        else:
            bad += 1
        if (i + 1) >= min_epochs and bad >= patience:
            return i + 1
    return epochs


@pytest.mark.gpu
@pytest.mark.parametrize("name,key", [("CTGAN", "loss_g"), ("TVAE", "loss")])
def test_early_stop_epoch_is_the_same_as_before(sample_data, name, key):
    if name == "CTGAN":
        from stg.CTGAN.ctgan import CTGAN as cls
        model = cls(epochs=40, batch_size=10, verbose=False, patience=2, min_epochs=3, seed=0)
    else:
        from stg.TVAE.TVAE import TVAE as cls
        model = cls(epochs=40, batch_size=10, patience=2, min_epochs=3, seed=0)
    rec = Recorder()
    model.set_recorder(rec)
    model.fit(sample_data)
    epochs = [r for r in rec.train if "step" not in r]
    values = [r[key] if r[key] is not None else math.nan for r in epochs]
    assert len(epochs) == _old_stop_epoch(values, 2, 3, 40)
    assert model.current_epoch == len(epochs)
