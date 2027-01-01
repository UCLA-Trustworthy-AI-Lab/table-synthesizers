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
    seed = _manifest(tmp / "out", "Identity", "p1")["seed"]
    assert seen == [{"model": "Identity", "N": 7, "seed": seed}]   # some models refuse an unknown setting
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


# ---- the seed of a run ------------------------------------------------------

def _manifest(out, model, run_id):
    return json.loads((out / model / run_id / "manifest.json").read_text())


def _fake_model(takes_random_state):
    """A model that keeps the settings and the calls of set_seed()."""
    from stg.identity import Identity

    class Fake(Identity):
        made = []

        def __init__(self, data_info=None, seed=None, **kwargs):
            super().__init__(data_info=data_info, seed=seed)
            self.got, self.calls = {"seed": seed, **kwargs}, []
            self.made.append(self)

        def set_seed(self, seed=None):
            self.calls.append(seed)

    if takes_random_state:
        Fake._SYNTHCITY_PARAMS = {"random_state"}
    return Fake


def _run_fake(run_inputs, monkeypatch, model, takes_random_state=False, **settings):
    from stg.tableSynthesizer import DEFAULT_MODELS
    tmp, config, data = run_inputs
    fake = _fake_model(takes_random_state)
    monkeypatch.setitem(DEFAULT_MODELS, model, fake)
    config.write_text(json.dumps({"model": model, "N": 7, **settings}))
    _main_in_process(monkeypatch, config, data, tmp / "out", "s1").main()
    (made,) = fake.made
    run = tmp / "out" / model / "s1"
    assert json.loads((run / "config.json").read_text()) == {"model": model, "N": 7, **settings}
    return made, _manifest(tmp / "out", model, "s1")["seed"]


def test_each_run_gets_a_new_seed_and_records_it(run_inputs, monkeypatch):
    tmp, config, data = run_inputs
    for run_id in ("a", "b"):
        _main_in_process(monkeypatch, config, data, tmp / "out", run_id).main()
    seeds = [_manifest(tmp / "out", "Identity", run_id)["seed"] for run_id in ("a", "b")]
    assert all(type(seed) is int and 0 <= seed < 2**31 for seed in seeds)
    assert seeds[0] != seeds[1]


@pytest.mark.parametrize("takes_random_state", [False, True])
def test_the_new_seed_reaches_the_model(run_inputs, monkeypatch, takes_random_state):
    made, seed = _run_fake(run_inputs, monkeypatch, "CTGAN", takes_random_state)
    assert made.got["seed"] == seed
    assert made.got.get("random_state") == (seed if takes_random_state else None)
    assert seed in made.calls


@pytest.mark.parametrize("settings, expected", [
    ({"seed": 0}, 0), ({"random_state": 7}, 7), ({"seed": 3, "random_state": 7}, 7), ({"seed": None, "random_state": 7}, 7)])
def test_a_seed_in_the_config_is_used_and_recorded(run_inputs, monkeypatch, settings, expected):
    made, seed = _run_fake(run_inputs, monkeypatch, "CTGAN", True, **settings)
    assert seed == expected
    assert made.got["random_state"] == expected


@pytest.mark.parametrize("model", ["AIM", "DPCART", "PATECTGAN"])
def test_a_model_with_privacy_noise_gets_no_new_seed(run_inputs, monkeypatch, model):
    """A person who knows the seed can remove the noise."""
    made, seed = _run_fake(run_inputs, monkeypatch, model, True)
    assert seed is None
    assert made.got.get("seed") is None and made.got.get("random_state") is None
    assert [call for call in made.calls if call is not None] == []


def test_the_manifest_shows_that_a_user_gave_a_seed_to_a_private_model(run_inputs, monkeypatch):
    made, seed = _run_fake(run_inputs, monkeypatch, "DPCART", True, seed=5)
    assert seed == 5 and made.got["seed"] == 5 and "random_state" not in made.got


def test_the_seed_has_no_effect_on_aim_so_the_manifest_has_none(run_inputs, monkeypatch):
    assert _run_fake(run_inputs, monkeypatch, "AIM", seed=5)[1] is None


@pytest.mark.parametrize("seed", ["5", 1.5, True, -1, 2**32])
def test_a_wrong_seed_stops_the_run_before_the_training(run_inputs, monkeypatch, seed):
    tmp, config, data = run_inputs
    config.write_text(json.dumps({"model": "Identity", "N": 7, "seed": seed}))
    module = _main_in_process(monkeypatch, config, data, tmp / "out", "w")
    with pytest.raises(ValueError, match="seed"):
        module.main()
    assert not (tmp / "out").exists()


@pytest.mark.parametrize("model", ["SMOTE", "ARF", "NFlow", "BayesianNetwork", "GREAT", "CLLM",
                                   "CART", "TabDiff", "TabSyn", "TabPFGen"])
def test_the_models_with_their_own_setting_get_random_state(model):
    from stg import run_seed
    from stg.tableSynthesizer import DEFAULT_MODELS
    if model not in DEFAULT_MODELS:
        pytest.skip(f"{model} is not installed")
    settings, seed = run_seed.settings(model, {"epochs": 2})
    assert settings == {"epochs": 2, "seed": seed, "random_state": seed}


def test_each_registered_model_accepts_the_seed():
    import inspect
    from stg import run_seed
    from stg.tableSynthesizer import DEFAULT_MODELS
    for model, kind in DEFAULT_MODELS.items():
        parameters = inspect.signature(kind.__init__).parameters
        any_name = any(p.kind is p.VAR_KEYWORD for p in parameters.values())
        for key in run_seed.settings(model, {})[0]:
            assert key in parameters or any_name, (model, key)


def test_the_recorded_seed_repeats_the_rows_of_smote(tmp_path):
    from stg.tableSynthesizer import DEFAULT_MODELS
    if "SMOTE" not in DEFAULT_MODELS:
        pytest.skip("SMOTE is not installed")
    data, config, out = tmp_path / "in", tmp_path / "config.json", tmp_path / "out"
    data.mkdir()
    rng = random.Random(0)
    lines = ["a_zscore,b_zscore,y_classLabels"] + [f"{rng.gauss(0, 1)},{rng.gauss(0, 1)},{i % 2}" for i in range(60)]
    (data / "transform_output.csv").write_text("\n".join(lines) + "\n")
    surfixes = {"a": "_zscore", "b": "_zscore", "y": "_classLabels"}
    (data / "checkpoint.json").write_text(json.dumps(
        {"transformers_parameters": {c: {"transformed_surfixes": [s]} for c, s in surfixes.items()}}))
    kinds = {"a": "continuous", "b": "continuous", "y": "categorical"}
    (data / "data_info.json").write_text(json.dumps({"encoded_width": 3, "transform_info": {
        c: {"original_dtype": k, "start_idx": i, "end_idx": i + 1, "transformed_dtypes": {c + surfixes[c]: k},
            "empirical_dist": [0.5, 0.5] if c == "y" else []} for i, (c, k) in enumerate(kinds.items())}}))

    def rows(run_id, **extra):
        config.write_text(json.dumps({"model": "SMOTE", "N": 20, "target_column": "y_classLabels", **extra}))
        result = _run(config, data, out, STG_RUN_ID=run_id)
        assert result.returncode == 0, result.stderr
        return _samples(out / "SMOTE" / run_id).read_text()

    first, second = rows("r1"), rows("r2")
    assert first != second
    assert rows("r3", seed=_manifest(out, "SMOTE", "r1")["seed"]) == first
