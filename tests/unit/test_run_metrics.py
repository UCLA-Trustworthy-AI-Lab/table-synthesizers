"""The run metrics recorder, the system monitor and the report() hook (#60 step 3)."""

import json
import math
import threading

import numpy as np
import pytest
import torch

from stg import run_metrics
from stg.base import BaseSynthesizer
from stg.run_metrics import Recorder, SystemMonitor, grad_norm, weight_norm


def _lines(data):
    return [json.loads(line) for line in data.decode("utf-8").splitlines()]


def test_report_keeps_step_epoch_and_values():
    rec = Recorder()
    rec.report(step=3, epoch=1, loss=0.5)
    (row,) = rec.train
    assert row["step"] == 3 and row["epoch"] == 1 and row["loss"] == 0.5
    assert row["elapsed_s"] >= 0 and "time" in row


def test_report_converts_tensors_and_numpy_to_float():
    rec = Recorder()
    rec.report(step=1, loss=torch.tensor(0.25), lr=np.float32(0.001), n=np.int64(4))
    row = rec.train[0]
    assert row["loss"] == 0.25 and isinstance(row["loss"], float)
    assert row["lr"] == pytest.approx(0.001)
    assert row["n"] == 4 and isinstance(row["n"], int)


def test_nan_and_inf_become_null_and_the_output_is_strict_json():
    rec = Recorder()
    rec.report(step=1, loss=float("nan"), gnorm=torch.tensor(float("inf")))
    data = rec.train_jsonl()
    assert b"NaN" not in data and b"Infinity" not in data
    (row,) = _lines(data)
    assert row["loss"] is None and row["gnorm"] is None


def test_concurrent_writers_lose_no_rows():
    rec = Recorder()

    def work(k):
        for i in range(500):
            rec.report(step=i, worker=k)

    threads = [threading.Thread(target=work, args=(k,)) for k in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(_lines(rec.train_jsonl())) == 2000


def test_samples_count_feeds_the_throughput():
    rec = Recorder()
    rec.report(step=1, samples=32)
    rec.report(step=2, samples=32)
    assert rec.progress() == (2, 64)


def test_grad_norm_does_not_change_the_gradients():
    layer = torch.nn.Linear(3, 1)
    layer(torch.ones(2, 3)).sum().backward()
    before = [p.grad.clone() for p in layer.parameters()]
    expected = math.sqrt(sum(float(g.pow(2).sum()) for g in before))
    assert grad_norm(layer.parameters()) == pytest.approx(expected)
    assert all(torch.equal(a, p.grad) for a, p in zip(before, layer.parameters()))


def test_grad_norm_is_none_with_no_gradients():
    assert grad_norm(torch.nn.Linear(3, 1).parameters()) is None


def test_weight_norm():
    layer = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[3.0, 4.0]]))
    assert weight_norm(layer.parameters()) == pytest.approx(5.0)


def test_monitor_takes_a_sample_at_start_and_at_stop():
    rec = Recorder()
    with SystemMonitor(rec, interval=3600):
        rec.report(step=1, samples=10)
    assert len(rec.system) == 2
    first, last = rec.system
    assert first["event"] == "start" and last["event"] == "stop"
    assert last["steps"] == 1 and last["samples"] == 10
    assert "steps_per_s" in last and "samples_per_s" in last


def test_monitor_stops_when_the_wrapped_code_raises():
    rec = Recorder()
    monitor = SystemMonitor(rec, interval=3600)
    with pytest.raises(RuntimeError):
        with monitor:
            raise RuntimeError("boom")
    assert rec.system[-1]["event"] == "stop"
    assert not monitor.is_alive()


def test_monitor_samples_on_each_interval():
    rec = Recorder()
    with SystemMonitor(rec, interval=0.05, probe=lambda path: {}):
        threading.Event().wait(0.3)
    assert sum(r["event"] == "tick" for r in rec.system) >= 2


def test_system_probe_works_without_psutil(monkeypatch):
    monkeypatch.setattr(run_metrics, "psutil", None)
    sample = run_metrics.collect_system(".")
    assert sample["disk_free_bytes"] > 0
    assert sample["max_rss_bytes"] > 0
    assert "cpu_percent" not in sample


def test_system_probe_with_psutil():
    pytest.importorskip("psutil")
    sample = run_metrics.collect_system(".")
    assert sample["rss_bytes"] > 0
    assert "cpu_percent" in sample


def test_cpu_percent_measures_the_time_between_two_samples():
    pytest.importorskip("psutil")
    import time
    run_metrics.collect_system(".")
    end = time.monotonic() + 0.3
    while time.monotonic() < end:
        sum(i * i for i in range(1000))
    assert run_metrics.collect_system(".")["cpu_percent"] > 0


def test_toy_report_is_off_with_no_recorder():
    toy = _Toy()
    assert toy.recording is False
    toy.set_recorder(Recorder())
    assert toy.recording is True


def test_system_jsonl_is_strict_json():
    rec = Recorder()
    with SystemMonitor(rec, interval=3600):
        pass
    assert len(_lines(rec.system_jsonl())) == 2


class _Toy(BaseSynthesizer):
    def __init__(self):
        super().__init__(enable_data_manager=False, enable_config_manager=False)


def test_base_report_does_nothing_with_no_recorder():
    _Toy().report(step=1, loss=1.0)


def test_base_report_goes_to_the_attached_recorder():
    toy, rec = _Toy(), Recorder()
    toy.set_recorder(rec)
    toy.report(step=1, loss=1.0)
    assert rec.train[0]["loss"] == 1.0


def test_a_model_with_a_recorder_can_be_pickled():
    import pickle
    toy, rec = _Toy(), Recorder()
    toy.set_recorder(rec)
    toy.report(step=1, loss=1.0)
    copy = pickle.loads(pickle.dumps(toy))
    assert copy._recorder.train == rec.train
    copy.report(step=2, loss=2.0)  # the lock works again after the copy
    assert len(copy._recorder.train) == 2


# --- Rows from a training subprocess (TabSyn, TabDiff) ---

def test_report_at_uses_the_given_wall_clock_time():
    import time as _time
    rec = Recorder()
    at = _time.time() - 5.0
    rec.report(epoch=1, loss=1.0, at=at)
    row = rec.train[0]
    assert "at" not in row
    assert row["elapsed_s"] == pytest.approx(-5.0, abs=0.5)
    from datetime import datetime
    stamp = datetime.fromisoformat(row["time"].replace("Z", "+00:00")).timestamp()
    assert stamp == pytest.approx(at, abs=0.01)


def test_read_child_metrics_skips_bad_lines_and_a_missing_file(tmp_path):
    path = tmp_path / "child.jsonl"
    path.write_text('{"epoch": 1, "loss": 0.5, "time": 100.0}\n'
                    'not json\n'
                    '{"epoch": 2, "loss": NaN, "time": 101.0}\n'
                    '{"epoch": 3, "lo')  # the child stopped in the middle of a line
    rows = run_metrics.read_child_metrics(str(path))
    assert [r["epoch"] for r in rows] == [1, 2]
    assert run_metrics.read_child_metrics(str(tmp_path / "missing.jsonl")) == []


def test_child_metrics_forwards_the_rows_with_the_tags(tmp_path):
    toy, rec = _Toy(), Recorder()
    toy.set_recorder(rec)
    with toy.child_metrics(phase="vae") as env:
        path = env[run_metrics.CHILD_METRICS_ENV]
        with open(path, "a") as f:
            f.write(json.dumps({"epoch": 1, "loss": 2.0, "time": 100.0}) + "\n")
    assert rec.train[0]["epoch"] == 1
    assert rec.train[0]["phase"] == "vae"
    assert rec.train[0]["loss"] == 2.0
    assert rec.train[0]["time"].startswith("1970-01-01T00:01:40")
    import os as _os
    assert not _os.path.exists(path)


def test_child_metrics_keeps_the_rows_when_the_subprocess_fails():
    toy, rec = _Toy(), Recorder()
    toy.set_recorder(rec)
    with pytest.raises(RuntimeError):
        with toy.child_metrics() as env:
            with open(env[run_metrics.CHILD_METRICS_ENV], "a") as f:
                f.write(json.dumps({"epoch": 1, "loss": 2.0, "time": 100.0}) + "\n")
            raise RuntimeError("subprocess failed")
    assert len(rec.train) == 1


def test_child_metrics_with_no_recorder_gives_no_file(monkeypatch):
    monkeypatch.setenv(run_metrics.CHILD_METRICS_ENV, "/tmp/from-a-parent.jsonl")
    with _Toy().child_metrics() as env:
        assert run_metrics.CHILD_METRICS_ENV not in env
