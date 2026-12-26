"""A failed training must stop the progress timer (#49).

The timer starts itself again. If it stays active after train() fails, the process never ends.
"""
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from stg.base import BaseSynthesizer
from stg.tableSynthesizer import DEFAULT_MODELS

INTERVAL = 0.05


class _Fails(BaseSynthesizer):
    """Like the wrappers: train() starts the timer and has no finally block."""

    def train(self, train_data, batch_size=32):
        self.start_threading()
        raise RuntimeError("training failed")


class _Works(BaseSynthesizer):
    def train(self, train_data, batch_size=32):
        """The help text of train()."""
        self.start_threading()
        self.first_message.wait(10)
        self.stop_threading()
        return "result"


def _timers(model):
    """The active timers of this model only, so that a different test cannot change the result."""
    return [t for t in threading.enumerate()
            if isinstance(t, threading.Timer) and getattr(t.function, "__self__", None) is model]


def _assert_no_timer(model):
    """The timer must also not start again after its interval."""
    end = time.time() + 2
    while _timers(model) and time.time() < end:
        time.sleep(INTERVAL)
    time.sleep(3 * INTERVAL)
    assert _timers(model) == []


@pytest.mark.parametrize("epochs", [3, None])
def test_failed_train_stops_the_timer_and_keeps_the_error(epochs):
    model = _Fails(checkpoint_interval_seconds=INTERVAL, epochs=epochs)
    with pytest.raises(RuntimeError, match="training failed"):
        model.train(None)
    _assert_no_timer(model)


def test_a_model_without_epochs_keeps_the_real_error():
    """stop_threading() calculated None + 1, so its TypeError hid the real error."""

    class Model(BaseSynthesizer):  # uses train() of the base class, as Identity does
        def _train(self, train_data):
            raise RuntimeError("training failed")

    model = Model(checkpoint_interval_seconds=INTERVAL, epochs=None)
    with pytest.raises(RuntimeError, match="training failed"):
        model.train(DataLoader(torch.zeros(8, 2), batch_size=4))
    _assert_no_timer(model)


def test_failed_train_does_not_report_that_the_training_is_complete():
    messages = []

    class Sender:
        def reportLoss(self, loss, epochs, seconds, message, passed):
            messages.append(message)

    with pytest.raises(RuntimeError, match="training failed"):
        _Fails(checkpoint_interval_seconds=INTERVAL, epochs=3, messageSender=Sender()).train(None)
    assert "Training completed!" not in messages


def test_successful_train_keeps_its_result_and_can_run_again():
    messages = []

    class Sender:
        def reportLoss(self, loss, epochs, seconds, message, passed):
            messages.append(message)
            model.first_message.set()

    model = _Works(checkpoint_interval_seconds=INTERVAL, epochs=3, messageSender=Sender())
    model.first_message = threading.Event()
    for _ in range(2):
        model.current_epoch = 0
        messages.clear()
        model.first_message.clear()
        assert model.train(None) == "result"
        assert "Transforming real dataset.." in messages  # the timer worked during the training
        assert messages[-1] == "Training completed!"
    _assert_no_timer(model)
    assert _Works.train.__doc__ == "The help text of train()."


@pytest.mark.parametrize("name", sorted(DEFAULT_MODELS))
def test_each_model_stops_the_timer_when_its_training_fails(name, monkeypatch):
    """The model must also not report "Training completed!"."""
    messages = []

    class Sender:
        def reportLoss(self, loss, epochs, seconds, message, passed):
            messages.append(message)

    cls = DEFAULT_MODELS[name]
    if not issubclass(cls, BaseSynthesizer):
        pytest.skip(f"{name} does not use the progress timer")
    try:
        model = cls(**({"api_key": "not-a-key"} if name == "CLLM" else {}))
    except ImportError as exc:
        pytest.skip(f"{name}: {exc}")
    model.checkpoint_interval_seconds, model._epochs = INTERVAL, 3
    model.messageSender = Sender()

    def fail(*args, **kwargs):
        raise RuntimeError("training failed")

    def start_then_fail(self):
        """Fail at the first line after the timer starts, before any try block of the model."""
        start(self)
        fail()

    data = pd.DataFrame({"a": [0.5, 1.5, 2.5, 3.5] * 10, "b": [0, 1, 1, 0] * 10})
    if cls.train is BaseSynthesizer.train:
        monkeypatch.setattr(cls, "_train", fail)
        data = DataLoader(torch.tensor(data.to_numpy(), dtype=torch.float32), batch_size=8)
    else:
        start = BaseSynthesizer.start_threading
        monkeypatch.setattr(cls, "start_threading", start_then_fail)
    with pytest.raises(RuntimeError, match="training failed"):
        model.train(data)
    _assert_no_timer(model)
    assert "Training completed!" not in messages


@pytest.mark.parametrize("name, step", [("AIM", "_train"), ("DPCART", "_fit_trees"), ("TabDiff", "_run_subprocess")])
def test_a_model_with_its_own_train_does_not_report_success_after_a_failure(name, step, monkeypatch):
    if name not in DEFAULT_MODELS:
        pytest.skip(f"{name} is not installed")
    messages = []

    class Sender:
        def reportLoss(self, loss, epochs, seconds, message, passed):
            messages.append(message)

    def fail(*args, **kwargs):
        raise RuntimeError("the step failed")

    monkeypatch.setattr(DEFAULT_MODELS[name], step, fail)
    try:
        model = DEFAULT_MODELS[name]()
    except ImportError as exc:
        pytest.skip(f"{name}: {exc}")
    model.checkpoint_interval_seconds, model._epochs, model.messageSender = INTERVAL, 3, Sender()
    with pytest.raises(RuntimeError, match="the step failed"):
        model.train(pd.DataFrame({"a": [0.5, 1.5, 2.5, 3.5] * 10, "b": ["x", "y", "y", "x"] * 10}))
    _assert_no_timer(model)
    assert "Training completed!" not in messages


def test_a_model_that_fails_in_its_training_loop_does_not_report_success():
    messages = []

    class Sender:
        def reportLoss(self, loss, epochs, seconds, message, passed):
            messages.append(message)

    class Model(BaseSynthesizer):   # uses train() of the base class
        def _train(self, train_data):
            if self.fails:
                raise RuntimeError("training failed")

    data = DataLoader(torch.zeros(8, 2), batch_size=4)
    model = Model(checkpoint_interval_seconds=60, epochs=3, messageSender=Sender())
    model.fails = True
    with pytest.raises(RuntimeError, match="training failed"):
        model.train(data)
    assert "Training completed!" not in messages
    model.fails = False
    model.train(data)
    assert messages[-1] == "Training completed!"


def test_the_process_ends_after_a_failed_training():
    code = textwrap.dedent("""
        from stg.base import BaseSynthesizer
        class Model(BaseSynthesizer):
            def fit(self, data):  # not train(), so only the daemon flag can help
                self.start_threading()
                raise RuntimeError("training failed")
        Model(checkpoint_interval_seconds=1, epochs=1).fit(None)
    """)
    src = Path(__file__).resolve().parents[2] / "src"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
                            cwd=src)
    assert result.returncode == 1 and "training failed" in result.stderr
