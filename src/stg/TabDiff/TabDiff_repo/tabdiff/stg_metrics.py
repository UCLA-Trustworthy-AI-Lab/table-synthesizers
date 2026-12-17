"""stg: send the epoch metrics of this training subprocess to the stg parent (#60).

The stg parent sets STG_CHILD_METRICS_FILE to a local file only when it records
metrics. Each call to log() appends one JSON row to that file, with "time" as
time.time(). Without the variable, log() does nothing. This module uses only the
standard library, so that this vendored code does not import stg.
"""
import json
import numbers
import os
import time

ENV = "STG_CHILD_METRICS_FILE"


def _flatten(values, prefix=""):
    """Keep the numbers only. A nested dict {"ema": {"a": 1}} becomes {"ema/a": 1}."""
    out = {}
    for key, value in values.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(_flatten(value, name + "/"))
            continue
        if hasattr(value, "item") and callable(value.item):
            try:
                value = value.item()
            except (ValueError, RuntimeError):
                continue
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            continue
        out[name] = int(value) if isinstance(value, numbers.Integral) else float(value)
    return out


def log(values):
    path = os.environ.get(ENV)
    if not path:
        return
    row = _flatten(values)
    row["time"] = time.time()
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


class JsonlLogger:
    """A logger with the two methods that the TabDiff Trainer calls."""

    def define_metric(self, *args, **kwargs):
        pass

    def log(self, values):
        log(values)
