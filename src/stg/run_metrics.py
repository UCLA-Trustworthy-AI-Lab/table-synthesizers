"""Training and system metrics for one run (#60 step 3).

A model calls ``BaseSynthesizer.report(...)`` from its training loop, and the
values go to a ``Recorder``. A ``SystemMonitor`` thread adds system samples to the
same recorder. Storage is write-once and S3 has no append, so the recorder keeps
the rows in memory, and ``main.py`` writes ``metrics/train.jsonl`` and
``metrics/system.jsonl`` one time at the end of the run.
"""

import json
import math
import numbers
import os
import resource
import shutil
import sys
import threading
import time
from datetime import datetime, timezone

try:  # The gpu and synthcity images have psutil. The base image does not.
    import psutil
except ImportError:  # pragma: no cover - depends on the image
    psutil = None

try:  # NVML gives GPU use, power and temperature. No image installs it yet.
    import pynvml
except ImportError:  # pragma: no cover - depends on the image
    pynvml = None

__all__ = ["CHILD_METRICS_ENV", "Recorder", "SystemMonitor", "collect_system", "grad_norm",
           "read_child_metrics", "weight_norm"]

# A training subprocess (TabSyn, TabDiff) appends one JSON row for each epoch to the
# local file that this variable names. BaseSynthesizer.child_metrics() makes the file
# and sends the rows to the recorder when the subprocess ends.
CHILD_METRICS_ENV = "STG_CHILD_METRICS_FILE"


def _clean(value):
    """Make one value JSON-safe: tensors and numpy scalars to numbers, NaN and inf to None."""
    if hasattr(value, "item") and callable(value.item):
        try:
            value = value.item()
        except (ValueError, RuntimeError):
            return str(value)
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        value = float(value)
        return value if math.isfinite(value) else None
    return str(value)


def _now(at=None):
    stamp = datetime.now(timezone.utc) if at is None else datetime.fromtimestamp(at, timezone.utc)
    return stamp.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _jsonl(rows):
    return "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows).encode("utf-8")


def read_child_metrics(path):
    """Read the rows that a training subprocess wrote. Skip each line that is not a JSON object."""
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.readlines()
    except OSError:
        return []
    rows = []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


class Recorder:
    """Keeps the training rows and the system rows of one run. It is safe for threads."""

    def __init__(self):
        self._lock = threading.Lock()
        self._t0 = time.monotonic()
        self._wall0 = time.time()
        self._steps = 0
        self._samples = 0
        self.train = []
        self.system = []

    def __getstate__(self):
        # A lock cannot be pickled. Drop it, and make a new one in __setstate__.
        state = self.__dict__.copy()
        del state["_lock"]
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._lock = threading.Lock()

    def elapsed(self):
        return time.monotonic() - self._t0

    def report(self, *, step=None, epoch=None, samples=None, at=None, **values):
        """Add one training row. ``samples`` is the count of rows in this step (for samples/s).

        ``at`` is the wall-clock time (``time.time()``) of a row that another process
        recorded earlier. Without it, the row gets the time now.
        """
        if at is None:
            row = {"time": _now(), "elapsed_s": round(self.elapsed(), 4)}
        else:
            wall0 = getattr(self, "_wall0", time.time() - self.elapsed())
            row = {"time": _now(at), "elapsed_s": round(at - wall0, 4)}
        if step is not None:
            row["step"] = int(step)
        if epoch is not None:
            row["epoch"] = int(epoch)
        row.update({k: _clean(v) for k, v in values.items()})
        with self._lock:
            if step is not None:
                self._steps += 1
            if samples:
                self._samples += int(samples)
            self.train.append(row)

    def add_system(self, row):
        with self._lock:
            self.system.append({k: _clean(v) for k, v in row.items()})

    def progress(self):
        """Return (steps, samples) reported so far."""
        with self._lock:
            return self._steps, self._samples

    def train_jsonl(self):
        with self._lock:
            return _jsonl(list(self.train))

    def system_jsonl(self):
        with self._lock:
            return _jsonl(list(self.system))


def _norm(tensors):
    # Add the squares on the device, then copy one number to the host (one GPU sync).
    tensors = list(tensors)
    if not tensors:
        return None
    return math.sqrt(sum(t.detach().float().pow(2).sum() for t in tensors).item())


def grad_norm(parameters):
    """The L2 norm of all gradients. It does not change the gradients. None if no gradients."""
    return _norm(p.grad for p in parameters if p.grad is not None)


def weight_norm(parameters):
    """The L2 norm of all weights."""
    return _norm(parameters) or 0.0


def _proc_io():
    """Bytes that this process read from and wrote to storage (Linux /proc)."""
    try:
        with open("/proc/self/io") as handle:
            fields = dict(line.split(": ") for line in handle.read().splitlines())
        return int(fields["read_bytes"]), int(fields["write_bytes"])
    except (OSError, KeyError, ValueError):
        return None


def _gpu():
    out = {}
    try:
        import torch
    except ImportError:  # pragma: no cover
        torch = None
    if torch is not None and torch.cuda.is_available():
        out["gpu_mem_allocated_bytes"] = torch.cuda.memory_allocated()
        out["gpu_mem_reserved_bytes"] = torch.cuda.memory_reserved()
    if pynvml is not None:
        try:
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            out.update(gpu_util_percent=util.gpu, gpu_mem_used_bytes=mem.used,
                       gpu_mem_total_bytes=mem.total,
                       gpu_power_w=pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0,
                       gpu_temp_c=pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
        except Exception:  # pragma: no cover - needs a GPU
            pass
    return out


_PROCESS = None


def _process():
    # Keep one Process: cpu_percent() measures the time since the last call on the same object.
    global _PROCESS
    if _PROCESS is None or _PROCESS.pid != os.getpid():
        _PROCESS = psutil.Process()
    return _PROCESS


def collect_system(path="."):
    """One sample of system values. It uses psutil if the image has it, else the stdlib."""
    sample = {"disk_free_bytes": shutil.disk_usage(path).free}
    usage = resource.getrusage(resource.RUSAGE_SELF)
    # ru_maxrss is in KiB on Linux and in bytes on macOS.
    sample["max_rss_bytes"] = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    sample["cpu_user_s"] = usage.ru_utime
    sample["cpu_system_s"] = usage.ru_stime
    if hasattr(os, "getloadavg"):
        sample["load_avg_1m"] = os.getloadavg()[0]
    if psutil is not None:
        proc = _process()
        sample["cpu_percent"] = proc.cpu_percent(interval=None)
        sample["rss_bytes"] = proc.memory_info().rss
        sample["system_mem_percent"] = psutil.virtual_memory().percent
    io = _proc_io()
    if io is not None:
        sample["disk_read_bytes"], sample["disk_write_bytes"] = io
    sample.update(_gpu())
    return sample


class SystemMonitor(threading.Thread):
    """A daemon thread that adds a system sample at start, on each interval, and at stop.

    Use it as a context manager around the training. Each sample also holds steps/s
    and samples/s since the last sample, from the counts in the recorder.
    """

    def __init__(self, recorder, interval=10.0, path=".", probe=collect_system):
        super().__init__(name="stg-system-monitor", daemon=True)
        self.recorder = recorder
        self.interval = float(interval)
        self.path = path
        self.probe = probe
        self._stop_event = threading.Event()
        self._last = (time.monotonic(), 0, 0)

    def _sample(self, event):
        now = time.monotonic()
        steps, samples = self.recorder.progress()
        t0, s0, n0 = self._last
        dt = max(now - t0, 1e-9)
        row = {"time": _now(), "elapsed_s": round(self.recorder.elapsed(), 4), "event": event,
               "steps": steps, "samples": samples,
               "steps_per_s": (steps - s0) / dt if event != "start" else 0.0,
               "samples_per_s": (samples - n0) / dt if event != "start" else 0.0}
        try:
            row.update(self.probe(self.path))
        except Exception as exc:  # A probe error must not stop the training.
            row["probe_error"] = repr(exc)
        self._last = (now, steps, samples)
        self.recorder.add_system(row)

    def run(self):
        while not self._stop_event.wait(self.interval):
            self._sample("tick")

    def __enter__(self):
        self._sample("start")
        self.start()
        return self

    def __exit__(self, *exc):
        self._stop_event.set()
        self.join()
        self._sample("stop")
        return False
