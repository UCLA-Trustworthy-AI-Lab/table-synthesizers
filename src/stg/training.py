"""Common training units for the models: settings, early stop and progress reports.

- ``TrainingSettings`` holds the training settings with one name for each value.
  ``BaseSynthesizer`` keeps one in ``self.train_settings``. ``setting_alias`` keeps an
  old attribute name (for example ``_batch_size``) as a view of the setting.
- ``EarlyStopping`` is the early-stop rule that CTGAN and TVAE had in their loops.
- ``TrainingProgress`` counts the steps, times the epochs, reads the learning rates
  and sends the rows to ``BaseSynthesizer.report()``. A value that is callable is
  called only if a recorder is attached, so an unused metric costs nothing.
"""

import math
import time
from dataclasses import asdict, dataclass, fields
from typing import Optional

__all__ = ["EarlyStopping", "TrainingProgress", "TrainingSettings", "setting_alias"]


@dataclass
class TrainingSettings:
    """The training settings that many models share. Each model keeps its own defaults.

    The names are the constructor names that the configs use: ``epochs``,
    ``batch_size``, ``learning_rate``, ``weight_decay``, ``patience`` and ``min_epochs``.
    A model with more than one optimizer (CTGAN) keeps its own learning rates.
    """

    epochs: Optional[int] = None
    batch_size: Optional[int] = None
    learning_rate: Optional[float] = None
    weight_decay: Optional[float] = None
    patience: Optional[int] = None
    min_epochs: Optional[int] = None

    def update(self, **values):
        names = {f.name for f in fields(self)}
        unknown = sorted(set(values) - names)
        if unknown:
            raise TypeError(f"Unknown training settings: {unknown}. Known: {sorted(names)}")
        for name, value in values.items():
            setattr(self, name, value)
        return self

    def as_dict(self):
        """The settings that have a value."""
        return {k: v for k, v in asdict(self).items() if v is not None}


def _settings(obj):
    settings = obj.__dict__.get("train_settings")
    if settings is None:  # A model can set an alias before BaseSynthesizer.__init__ runs.
        settings = obj.__dict__["train_settings"] = TrainingSettings()
    return settings


def setting_alias(name):
    """A class attribute that reads and writes ``self.train_settings.<name>``.

    Use it to keep an old attribute name, for example ``_batch_size = setting_alias("batch_size")``.
    """
    def get(self):
        return getattr(_settings(self), name)

    def set_(self, value):
        setattr(_settings(self), name, value)

    return property(get, set_, doc=f"Alias of train_settings.{name}.")


class EarlyStopping:
    """Stop when the value did not go below its best for ``patience`` epochs.

    The rule does not stop before ``min_epochs``. An equal value or NaN is not an
    improvement. The model gives the value to watch (for example the epoch mean loss).
    """

    def __init__(self, patience, min_epochs=1):
        self.patience = patience
        self.min_epochs = min_epochs
        self.best = math.inf
        self.epochs_no_improve = 0
        self.epochs_seen = 0

    def update(self, value):
        """Add the value of the next epoch. Return True if the training must stop."""
        self.epochs_seen += 1
        if value < self.best:
            self.best = value
            self.epochs_no_improve = 0
        else:
            self.epochs_no_improve += 1
        return self.epochs_seen >= self.min_epochs and self.epochs_no_improve >= self.patience


class TrainingProgress:
    """Send the step rows and the epoch rows of one training to ``model.report()``.

    ``optimizers`` maps a metric name to an optimizer, for example
    ``{"lr_g": optimizerG}``. Each step row gets the learning rate of each optimizer.
    """

    def __init__(self, model, optimizers=None):
        self.model = model
        self.optimizers = dict(optimizers or {})
        self.global_step = 0
        self.epoch = None
        self._epoch_start = None

    def start_epoch(self, epoch):
        self.epoch = epoch
        self._epoch_start = time.monotonic()

    def _values(self, values):
        return {k: (v() if callable(v) else v) for k, v in values.items()}

    def step(self, samples=None, **values):
        """Count one step. If a recorder is attached, report the values and the learning rates."""
        self.global_step += 1
        if not self.model.recording:
            return
        lrs = {name: opt.param_groups[0]["lr"] for name, opt in self.optimizers.items()}
        self.model.report(step=self.global_step, epoch=self.epoch, samples=samples,
                          **self._values(values), **lrs)

    def end_epoch(self, **values):
        """If a recorder is attached, report the epoch values and the time of the epoch."""
        if not self.model.recording:
            return
        self.model.report(epoch=self.epoch, **self._values(values),
                          epoch_time_s=time.monotonic() - self._epoch_start)
