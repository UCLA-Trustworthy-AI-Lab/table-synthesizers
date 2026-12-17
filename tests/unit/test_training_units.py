"""Common training units: settings, early stop and the step/epoch reporter."""

import math

import pytest
import torch

from stg.base import BaseSynthesizer
from stg.run_metrics import Recorder
from stg.training import EarlyStopping, TrainingProgress, TrainingSettings, setting_alias


# ---- EarlyStopping ----

def test_early_stopping_stops_after_patience_epochs_with_no_improvement():
    stop = EarlyStopping(patience=2, min_epochs=1)
    assert [stop.update(v) for v in (3.0, 2.0, 2.5, 2.4)] == [False, False, False, True]
    assert stop.best == 2.0


def test_early_stopping_waits_for_min_epochs():
    stop = EarlyStopping(patience=1, min_epochs=4)
    assert [stop.update(v) for v in (1.0, 2.0, 3.0, 4.0)] == [False, False, False, True]


def test_early_stopping_counts_an_equal_value_and_nan_as_no_improvement():
    stop = EarlyStopping(patience=2, min_epochs=1)
    assert [stop.update(v) for v in (1.0, 1.0, math.nan)] == [False, False, True]


def _old_stop_epoch(values, patience, min_epochs, epochs):
    # The same copy of the old rule as in test_early_stop_characterization.py.
    best, bad = float("inf"), 0
    for i, value in enumerate(values):
        if value < best:
            best, bad = value, 0
        else:
            bad += 1
        if (i + 1) >= min_epochs and bad >= patience:
            return i + 1
    return epochs


def test_early_stopping_matches_the_old_rule():
    values = [5, 4, 4.5, 3, 3.1, 3.2, 2, 2.5, 2.6, 2.7]
    for patience in (1, 2, 3):
        for min_epochs in (1, 5, 9):
            stop, got = EarlyStopping(patience, min_epochs), len(values)
            for i, v in enumerate(values):
                if stop.update(v):
                    got = i + 1
                    break
            assert got == _old_stop_epoch(values, patience, min_epochs, len(values))


# ---- TrainingSettings and the old attribute names ----

class _Model(BaseSynthesizer):
    _batch_size = setting_alias("batch_size")
    learning_rate_old = setting_alias("learning_rate")

    def __init__(self, **kw):
        super().__init__(enable_data_manager=False, enable_config_manager=False, epochs=kw.pop("epochs", 5))
        self.train_settings.update(**kw)


def test_base_keeps_epochs_in_the_settings():
    model = _Model(epochs=7)
    assert model.train_settings.epochs == 7 and model._epochs == 7
    model._epochs = 9  # base.apply_config and stop_threading write _epochs
    assert model.train_settings.epochs == 9


def test_setting_alias_reads_and_writes_the_setting():
    model = _Model(batch_size=32, learning_rate=0.1)
    assert model._batch_size == 32 and model.learning_rate_old == 0.1
    model._batch_size = 64
    assert model.train_settings.batch_size == 64


def test_settings_update_refuses_an_unknown_name():
    with pytest.raises(TypeError, match="no_such"):
        TrainingSettings().update(no_such=1)


def test_settings_as_dict_has_the_set_values_only():
    assert TrainingSettings(epochs=3, patience=2).as_dict() == {"epochs": 3, "patience": 2}


# ---- TrainingProgress ----

class _Toy(BaseSynthesizer):
    def __init__(self):
        super().__init__(enable_data_manager=False, enable_config_manager=False)


def _opt(lr):
    return torch.optim.SGD(torch.nn.Linear(1, 1).parameters(), lr=lr)


def test_progress_counts_steps_and_reads_the_learning_rates():
    toy, rec = _Toy(), Recorder()
    toy.set_recorder(rec)
    progress = TrainingProgress(toy, optimizers={"lr_g": _opt(0.1), "lr_d": _opt(0.2)})
    progress.start_epoch(1)
    progress.step(samples=4, loss=torch.tensor(1.5))
    progress.step(samples=4, loss=1.0)
    progress.end_epoch(loss=1.25)
    first, second, epoch = rec.train
    assert (first["step"], second["step"]) == (1, 2)
    assert first["epoch"] == 1 and first["lr_g"] == 0.1 and first["lr_d"] == 0.2
    assert first["loss"] == 1.5
    assert "step" not in epoch and epoch["epoch"] == 1 and epoch["epoch_time_s"] >= 0
    assert rec.progress() == (2, 8)


def test_progress_calls_lazy_values_only_when_recording():
    calls = []

    def norm():
        calls.append(1)
        return 2.0

    toy = _Toy()
    progress = TrainingProgress(toy)
    progress.start_epoch(1)
    progress.step(samples=1, grad_norm=norm)
    progress.end_epoch(weight_norm=norm)
    assert calls == []
    rec = Recorder()
    toy.set_recorder(rec)
    progress.step(samples=1, grad_norm=norm)
    assert calls == [1] and rec.train[0]["grad_norm"] == 2.0


def test_progress_keeps_the_step_count_across_epochs():
    toy, rec = _Toy(), Recorder()
    toy.set_recorder(rec)
    progress = TrainingProgress(toy)
    for epoch in (1, 2):
        progress.start_epoch(epoch)
        progress.step(samples=1)
        progress.end_epoch()
    assert [r.get("step") for r in rec.train] == [1, None, 2, None]
    assert progress.global_step == 2
