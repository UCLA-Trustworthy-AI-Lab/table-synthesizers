"""main.py trains one model and writes one run folder with a manifest."""

import csv
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "main.py"
FIXTURE = ROOT / "tests" / "integration" / "test_data" / "dataloader"


@pytest.fixture
def run_inputs(tmp_path):
    data = tmp_path / "in"
    data.mkdir()
    for name in ("checkpoint.json", "data_info.json"):
        shutil.copy(FIXTURE / name, data / name)
    ckpt = json.loads((FIXTURE / "checkpoint.json").read_text())
    cols = [c + s for c, p in ckpt["transformers_parameters"].items() for s in p["transformed_surfixes"]]
    rng = random.Random(0)
    with open(data / "transform_output.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(cols)
        writer.writerows([[round(rng.random(), 4) for _ in cols] for _ in range(30)])
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"model": "Identity", "N": 7}))
    return tmp_path, config, data


def _run(config, data, out, **extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("STG_")}
    env.update(SYNTHESIZER_CONFIG_PATH=str(config), TRANSFORMED_DATA_PATH=str(data),
               SYNTHESIZER_OUTPUT_PATH=str(out), **extra)
    return subprocess.run([sys.executable, str(MAIN)], env=env, capture_output=True, text=True)


def _samples(run):
    """The file with the samples. The manifest gives its name."""
    return run / json.loads((run / "manifest.json").read_text())["synthetic_data"]


def test_writes_one_run_folder_with_a_manifest(run_inputs):
    tmp, config, data = run_inputs
    result = _run(config, data, tmp / "out", STG_RUN_ID="r1")
    assert result.returncode == 0, result.stderr
    run = tmp / "out" / "Identity" / "r1"
    assert re.fullmatch(r"r1_transform_output_Identity_7_\d+\.\d+\.\d+_\d{8}\.csv", _samples(run).name)
    assert not (run / "synthetic_data.csv").exists()
    rows = _samples(run).read_text().strip().splitlines()
    assert len(rows) == 1 + 7
    assert json.loads((run / "config.json").read_text()) == {"model": "Identity", "N": 7}
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["run_id"] == "r1"
    assert manifest["model"] == "Identity"
    assert manifest["storage"] == "local"
    assert manifest["outputs"][manifest["synthetic_data"]]["rows"] == 7
    assert set(manifest["inputs"]) == {"config.json", "transform_output.csv", "checkpoint.json", "data_info.json"}
    assert all(len(i["sha256"]) == 64 for i in manifest["inputs"].values())


def test_run_id_has_a_default(run_inputs):
    tmp, config, data = run_inputs
    assert _run(config, data, tmp / "out").returncode == 0
    (run,) = (tmp / "out" / "Identity").iterdir()
    assert run.name.endswith(tuple("0123456789abcdef")) and "Identity" in run.name


def test_a_run_never_overwrites_a_run(run_inputs):
    tmp, config, data = run_inputs
    assert _run(config, data, tmp / "out", STG_RUN_ID="same").returncode == 0
    again = _run(config, data, tmp / "out", STG_RUN_ID="same")
    assert again.returncode != 0
    assert "already exists" in again.stderr


def test_require_object_storage_refuses_local_paths(run_inputs):
    tmp, config, data = run_inputs
    result = _run(config, data, tmp / "out", STG_REQUIRE_OBJECT_STORAGE="1")
    assert result.returncode != 0
    assert "STG_REQUIRE_OBJECT_STORAGE" in result.stderr
    assert not (tmp / "out").exists()


def test_secret_in_the_config_is_refused(run_inputs):
    tmp, config, data = run_inputs
    config.write_text(json.dumps({"model": "Identity", "N": 7, "api_key": "sk-123"}))
    result = _run(config, data, tmp / "out")
    assert result.returncode != 0
    assert "api_key" in result.stderr and "sk-123" not in result.stderr


def test_model_choices_come_from_the_registry():
    result = subprocess.run([sys.executable, str(MAIN), "--help"], capture_output=True, text=True)
    assert result.returncode == 0
    for model in ("TabDiff", "GaussianCopula", "CTGAN"):
        assert model in result.stdout
    assert "LTM_VAE" not in result.stdout


def _jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_writes_the_metrics_files_and_lists_them_in_the_manifest(run_inputs):
    tmp, config, data = run_inputs
    result = _run(config, data, tmp / "out", STG_RUN_ID="m1")
    assert result.returncode == 0, result.stderr
    run = tmp / "out" / "Identity" / "m1"
    system = _jsonl(run / "metrics" / "system.jsonl")
    assert [r["event"] for r in system][0] == "start" and system[-1]["event"] == "stop"
    assert (run / "metrics" / "train.jsonl").exists()
    outputs = json.loads((run / "manifest.json").read_text())["outputs"]
    for name in ("metrics/train.jsonl", "metrics/system.jsonl"):
        data_bytes = (run / name).read_bytes()
        assert outputs[name]["sha256"] == hashlib.sha256(data_bytes).hexdigest()
        assert outputs[name]["rows"] == len(data_bytes.splitlines())


def _main_in_process(monkeypatch, config, data, out, run_id):
    import importlib.util
    for key in [k for k in os.environ if k.startswith("STG_")]:
        monkeypatch.delenv(key)
    monkeypatch.setenv("SYNTHESIZER_CONFIG_PATH", str(config))
    monkeypatch.setenv("TRANSFORMED_DATA_PATH", str(data))
    monkeypatch.setenv("SYNTHESIZER_OUTPUT_PATH", str(out))
    monkeypatch.setenv("STG_RUN_ID", run_id)
    monkeypatch.setattr(sys, "argv", ["main.py"])
    spec = importlib.util.spec_from_file_location("stg_main_under_test", MAIN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_model_reports_go_to_train_jsonl(run_inputs, monkeypatch):
    tmp, config, data = run_inputs
    module = _main_in_process(monkeypatch, config, data, tmp / "out", "m2")
    real_fit = module.TableSynthesizer.fit

    def fit(self, *a, **k):
        self.model.report(step=1, epoch=1, samples=4, loss=0.5)
        return real_fit(self, *a, **k)

    monkeypatch.setattr(module.TableSynthesizer, "fit", fit)
    module.main()
    (row,) = _jsonl(tmp / "out" / "Identity" / "m2" / "metrics" / "train.jsonl")
    assert row["loss"] == 0.5 and row["step"] == 1


def test_a_failed_run_keeps_its_metrics_and_writes_no_manifest(run_inputs, monkeypatch):
    tmp, config, data = run_inputs
    module = _main_in_process(monkeypatch, config, data, tmp / "out", "m3")

    def fit(self, *a, **k):
        self.model.report(step=1, loss=float("nan"))
        raise ValueError("Invalid loss_d!!!")

    monkeypatch.setattr(module.TableSynthesizer, "fit", fit)
    with pytest.raises(ValueError, match="Invalid loss_d"):
        module.main()
    run = tmp / "out" / "Identity" / "m3"
    assert not (run / "manifest.json").exists()
    (row,) = _jsonl(run / "metrics" / "train.jsonl")
    assert row["loss"] is None
    assert _jsonl(run / "metrics" / "system.jsonl")[-1]["event"] == "stop"


def test_a_bad_monitor_interval_stops_the_run_before_training(run_inputs):
    tmp, config, data = run_inputs
    result = _run(config, data, tmp / "out", STG_RUN_ID="m4", STG_SYSTEM_METRICS_INTERVAL="soon")
    assert result.returncode != 0
    assert "STG_SYSTEM_METRICS_INTERVAL" in result.stderr
    assert not (tmp / "out").exists()


def test_a_retry_after_a_failed_run_stops_before_training(run_inputs, monkeypatch):
    tmp, config, data = run_inputs
    module = _main_in_process(monkeypatch, config, data, tmp / "out", "m5")

    def fail(self, *a, **k):
        raise ValueError("Invalid loss_d!!!")

    monkeypatch.setattr(module.TableSynthesizer, "fit", fail)
    with pytest.raises(ValueError):
        module.main()
    calls = []
    monkeypatch.setattr(module.TableSynthesizer, "fit", lambda self, *a, **k: calls.append(1))
    with pytest.raises(module.storage.StorageError, match="already exists"):
        module.main()
    assert calls == []


def test_an_infinite_monitor_interval_is_refused(run_inputs):
    tmp, config, data = run_inputs
    result = _run(config, data, tmp / "out", STG_RUN_ID="m6", STG_SYSTEM_METRICS_INTERVAL="inf")
    assert result.returncode != 0
    assert "STG_SYSTEM_METRICS_INTERVAL" in result.stderr


class _StopAfterFit(Exception):
    pass


def test_main_gives_tabdiff_a_dataframe(run_inputs, monkeypatch):
    """TabDiffSynthesizer.train() refuses a DataLoader, so main.py must give it the DataFrame."""
    import pandas as pd
    tmp, config, data = run_inputs
    config.write_text(json.dumps({"model": "TabDiff", "N": 7}))
    module = _main_in_process(monkeypatch, config, data, tmp / "out", "tabdiff-df")
    seen = []

    def fit(self, training_data, *a, **k):
        seen.append(training_data)
        raise _StopAfterFit()

    monkeypatch.setattr(module.TableSynthesizer, "fit", fit)
    with pytest.raises(_StopAfterFit):
        module.main()
    assert isinstance(seen[0], pd.DataFrame)


def _registry():
    """Map each model name in tableSynthesizer.py to its class name, from the source."""
    import re
    text = (ROOT / "src" / "stg" / "tableSynthesizer.py").read_text()
    pairs = re.findall(r'"(\w+)"\s*:\s*(\w+)', text.split("DEFAULT_MODELS = {", 1)[1].split("}", 1)[0])
    pairs += re.findall(r'DEFAULT_MODELS\["(\w+)"\]\s*=\s*(\w+)', text)
    return dict(pairs)


def _classes_that_refuse_a_dataloader():
    """Each wrapper class whose source raises 'only supports DataFrame input'."""
    import re
    names = set()
    for path in (ROOT / "src" / "stg").rglob("*.py"):
        text = path.read_text(errors="ignore")
        if "only supports DataFrame input" in text:
            names.update(re.findall(r"^class (\w+)", text, flags=re.M))
    return names


def test_main_gives_a_dataframe_to_each_model_that_refuses_a_dataloader():
    """#76: a model that refuses a DataLoader must be in DATAFRAME_MODELS, or main.py cannot train it."""
    import ast
    tree = ast.parse(MAIN.read_text())
    (listed,) = [ast.literal_eval(node.value) for node in tree.body
                 if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "DATAFRAME_MODELS"]
    refuse = _classes_that_refuse_a_dataloader()
    registry = _registry()
    assert "TabDiff" in registry and "TabDiffSynthesizer" in refuse  # the scan finds the models
    missing = sorted(name for name, cls in registry.items()
                     if cls in refuse and name.lower() not in listed)
    assert missing == []


def test_a_run_with_fewer_rows_than_n_fails_and_writes_no_manifest(run_inputs, monkeypatch):
    """#82: a model that returns fewer rows than N must not give a complete run folder."""
    import pandas as pd
    tmp, config, data = run_inputs
    module = _main_in_process(monkeypatch, config, data, tmp / "out", "short")
    monkeypatch.setattr(module.TableSynthesizer, "sample", lambda self, n: pd.DataFrame())
    with pytest.raises(ValueError, match="0 rows.*N = 7"):
        module.main()
    run = tmp / "out" / "Identity" / "short"
    assert not (run / "manifest.json").exists()
    assert not list(run.glob("*.csv"))
    assert (run / "metrics" / "system.jsonl").exists()


def test_the_log_goes_to_stderr_in_the_chosen_format(run_inputs):
    tmp, config, data = run_inputs
    result = _run(config, data, tmp / "out", STG_LOG_FORMAT="json", STG_LOG_LEVEL="INFO")
    assert result.returncode == 0, result.stderr
    records = [json.loads(line) for line in result.stderr.splitlines() if line.startswith('{"time"')]
    assert any(r["logger"].startswith("stg.") and r["level"] == "INFO" for r in records)
    bad = _run(config, data, tmp / "out2", STG_LOG_LEVEL="loud")
    assert bad.returncode != 0 and "STG_LOG_LEVEL" in bad.stderr
    assert not (tmp / "out2").exists()


def test_wandb_without_the_package_or_the_key_stops_before_the_run(run_inputs):
    tmp, config, data = run_inputs
    env = {"STG_WANDB": "1", "WANDB_API_KEY": "", "WANDB_API_KEY_FILE": "", "WANDB_MODE": ""}
    result = _run(config, data, tmp / "out", **env)
    assert result.returncode != 0
    assert "table-synthesizers[wandb]" in result.stderr or "WANDB_API_KEY" in result.stderr
    assert not (tmp / "out").exists()


def test_the_model_gets_a_known_range_in_z_scores_and_the_run_keeps_the_original_units(run_inputs, monkeypatch):
    tmp, config, data = run_inputs
    own = {"model": "Identity", "N": 7, "domain": {"age": [0, 120]}}
    config.write_text(json.dumps(own))
    module = _main_in_process(monkeypatch, config, data, tmp / "out", "d1")
    real, seen, exported = module.TableSynthesizer, [], []

    def spy(model, settings, data_info):
        seen.append(settings["domain"])
        return real(model, settings, data_info)
    monkeypatch.setattr(module, "TableSynthesizer", spy)
    monkeypatch.setattr(module.wandb_export, "enabled", lambda **k: True)
    monkeypatch.setattr(module.wandb_export, "check", lambda: None)
    monkeypatch.setattr(module.wandb_export, "export", lambda *a, **k: exported.append(a[3]))
    module.main()
    scale = json.loads((FIXTURE / "checkpoint.json").read_text())["transformers_parameters"]["age"][
        "transformer_parameters"]
    low, high = seen[0].pop("age_zscore")
    assert seen == [{}]
    assert [v * scale["std_"] + scale["mean_"] for v in (low, high)] == pytest.approx([0, 120])
    # The range of the z-scores and the known range together give the exact mean and standard deviation.
    assert json.loads((tmp / "out" / "Identity" / "d1" / "config.json").read_text()) == own
    assert exported == [own]


def test_the_config_gives_the_source_and_the_format_of_the_samples(run_inputs, monkeypatch):
    import pandas as pd
    tmp, config, data = run_inputs
    own = {"model": "Identity", "N": 7, "source_filename": "raw/adult_2024.csv", "output_format": "parquet"}
    config.write_text(json.dumps(own))
    module = _main_in_process(monkeypatch, config, data, tmp / "out", "p1")
    real, seen = module.TableSynthesizer, []

    def spy(model, settings, data_info):
        seen.append(settings)
        return real(model, settings, data_info)
    monkeypatch.setattr(module, "TableSynthesizer", spy)
    module.main()
    run = tmp / "out" / "Identity" / "p1"
    assert re.fullmatch(r"p1_adult_2024_Identity_7_[\d.]+_\d{8}\.parquet", _samples(run).name)
    assert len(pd.read_parquet(_samples(run))) == 7
    assert seen == [{"model": "Identity", "N": 7}]   # some models refuse an unknown setting
    assert json.loads((run / "config.json").read_text()) == own


@pytest.mark.parametrize("change", [{"output_format": "xlsx"}, {"source_filename": "a" * 300}])
def test_a_wrong_name_or_format_stops_before_the_training(run_inputs, change):
    tmp, config, data = run_inputs
    config.write_text(json.dumps({"model": "Identity", "N": 7, **change}))
    result = _run(config, data, tmp / "out", STG_RUN_ID="w1")
    assert result.returncode != 0 and next(iter(change)) in result.stderr
    assert not (tmp / "out").exists()


def test_the_name_has_the_number_of_rows_in_the_file(run_inputs, monkeypatch):
    """A model can give more rows than N."""
    tmp, config, data = run_inputs
    module = _main_in_process(monkeypatch, config, data, tmp / "out", "n1")
    sample = module.TableSynthesizer.sample
    monkeypatch.setattr(module.TableSynthesizer, "sample", lambda self, n: sample(self, n=n + 2))
    module.main()
    file = _samples(tmp / "out" / "Identity" / "n1")
    assert "_Identity_9_" in file.name and len(file.read_text().splitlines()) == 1 + 9
