"""The service modes: train a model and keep it, then sample from it, with folders only."""
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from stg import service
from stg.AIM.AIM import AIM_AVAILABLE
from stg.tableSynthesizer import DEFAULT_MODELS, TableSynthesizer

CONFIG = {"CTGAN": {"epochs": 2, "batch_size": 50}, "TVAE": {"epochs": 2, "batch_size": 50},
          "TabDDPM": {"steps": 20, "num_timesteps": 10}, "AIM": {},
          "TabDiff": {"epochs": 2, "num_diffusion_steps": 5}, "TabSyn": {"epochs": 2},
          "AutoDiff": {"n_epochs": 2, "diff_n_epochs": 2, "num_batches_per_epoch": 5}}
# AIM is always in DEFAULT_MODELS, also when its library is not installed.
INSTALLED = {m for m in DEFAULT_MODELS if m != "AIM" or AIM_AVAILABLE}
MODELS = [pytest.param(m, marks=pytest.mark.skipif(m not in INSTALLED, reason=f"{m} is not installed"))
          for m in CONFIG]


def _inputs(folder, model, rows=300):
    folder.mkdir()
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x_z": rng.normal(size=rows), "g_l": rng.choice([0, 1, 2], rows)})
    df.to_csv(folder / "transform_output.csv", index=False)
    kinds = {"x": ("_z", "continuous"), "g": ("_l", "categorical")}
    info = {c: {"original_dtype": k, "start_idx": i, "end_idx": i + 1, "transformed_dtypes": {c + s: k},
                "empirical_dist": df[c + s].value_counts(normalize=True).sort_index().tolist()
                if k == "categorical" else []} for i, (c, (s, k)) in enumerate(kinds.items())}
    (folder / "data_info.json").write_text(json.dumps({"transform_info": info, "encoded_width": 2}))
    (folder / "checkpoint.json").write_text(json.dumps(
        {"transformers_parameters": {c: {"transformed_surfixes": [s]} for c, (s, _) in kinds.items()}}))
    (folder / "config.json").write_text(json.dumps(CONFIG[model]))
    return folder


class Run:
    def __init__(self, tmp, model="CTGAN", rows=300):
        self.tmp, self.input = tmp, _inputs(tmp / "in", model, rows)
        self.model, self.out, self.reason = tmp / "model", tmp / "out", tmp / "reason.txt"
        self.base = {"STG_MODEL": model, "STG_RUN_ID": "r1", "STG_REASON_FILE": str(self.reason)}

    def train(self, **env):
        return service.main({**self.base, "STG_MODE": "train", "STG_INPUT_DIR": str(self.input),
                             "STG_MODEL_DIR": str(self.model), **env})

    def sample(self, **env):
        return service.main({**self.base, "STG_MODE": "sample", "STG_SAMPLES": "20",
                             "STG_MODEL_DIR": str(self.model), "STG_OUTPUT_DIR": str(self.out), **env})

    def record(self):
        return json.loads((self.out / "run.json").read_text())

    def samples(self):
        """The file with the samples. run.json gives its name."""
        return self.out / self.record()["synthetic_data"]


@pytest.fixture
def run(tmp_path):
    torch.manual_seed(0)
    np.random.seed(0)
    return Run(tmp_path)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("model", MODELS)
def test_train_keeps_the_model_and_sample_uses_it_without_training(tmp_path, model, monkeypatch):
    run = Run(tmp_path, model)
    assert run.train() == 0, run.reason.read_text()
    meta = json.loads((run.model / "run_meta.json").read_text())
    assert meta["model"] == model
    assert meta["columns"] == ["x_z", "g_l"]
    assert meta["model_sha256"] == _sha(run.model / "model.pt")
    assert meta["inputs"]["transform_output.csv"]["sha256"] == _sha(run.input / "transform_output.csv")
    assert set(meta["inputs"]) == {"transform_output.csv", "checkpoint.json", "data_info.json", "config.json"}
    if model != "AIM":  # AIM has no steps, so it reports no loss
        assert (run.model / "metrics" / "train.jsonl").read_text().strip()
    assert (run.model / "metrics" / "system.jsonl").read_text().strip()

    def no_training(*args, **kwargs):
        raise AssertionError("sampling must not train")
    monkeypatch.setattr("stg.tableSynthesizer.TableSynthesizer.fit", no_training)
    assert run.sample() == 0, run.reason.read_text()
    samples = pd.read_csv(run.samples())
    assert list(samples) == ["x_z", "g_l"] and len(samples) == 20
    record = run.record()
    assert record["samples"] == 20 and record["model"] == model
    assert record["model_sha256"] == meta["model_sha256"]
    assert record["outputs"][run.samples().name]["sha256"] == _sha(run.samples())
    assert record["output_check"]["failures"] == []
    assert "do not measure quality or privacy" in record["output_check"]["note"]
    assert (run.out / "metrics" / "train.jsonl").exists()


@pytest.mark.parametrize("model", MODELS)
def test_the_saved_model_does_not_hold_the_training_rows(tmp_path, model):
    sizes = []
    for rows in (300, 6000):
        folder = tmp_path / str(rows)
        folder.mkdir()
        run = Run(folder, model, rows)
        assert run.train() == 0
        sizes.append((run.model / "model.pt").stat().st_size)
    assert abs(sizes[1] - sizes[0]) < 5000, sizes


@pytest.mark.parametrize("model", MODELS)
def test_each_sample_run_gives_new_rows_and_records_its_seed(tmp_path, model):
    run = Run(tmp_path, model)
    assert run.train() == 0, run.reason.read_text()
    tables, seeds = [], []
    for name in ("a", "b"):
        run.out = tmp_path / name
        assert run.sample() == 0, run.reason.read_text()
        tables.append(run.samples().read_bytes())
        seeds.append(run.record()["seed"])
    assert tables[0] != tables[1]
    assert seeds[0] != seeds[1] and all(isinstance(s, int) and 0 <= s < 2**32 for s in seeds)


@pytest.mark.parametrize("model", MODELS)
def test_the_recorded_seed_gives_the_same_samples(tmp_path, model, monkeypatch):
    run = Run(tmp_path, model)
    assert run.train() == 0, run.reason.read_text()
    monkeypatch.setattr(service, "_new_seed", lambda: 1234)
    tables = []
    for name in ("a", "b"):
        run.out = tmp_path / name
        assert run.sample() == 0, run.reason.read_text()
        tables.append(run.samples().read_bytes())
    assert tables[0] == tables[1] and run.record()["seed"] == 1234


@pytest.mark.parametrize("model", MODELS)
def test_the_record_has_the_seed_of_the_training(tmp_path, model, monkeypatch):
    monkeypatch.setattr(service, "_new_seed", lambda: 77)
    run = Run(tmp_path, model)
    assert run.train() == 0 and run.sample() == 0, run.reason.read_text()
    # A person who knows the seed of a private training can remove its noise. So AIM uses none.
    assert run.record()["training"]["seed"] == (None if model == "AIM" else 77)


def test_a_seed_in_the_config_is_the_seed_of_the_training(run):
    (run.input / "config.json").write_text(json.dumps({**CONFIG["CTGAN"], "seed": 5}))
    assert run.train() == 0, run.reason.read_text()
    assert json.loads((run.model / "run_meta.json").read_text())["seed"] == 5


@pytest.mark.skipif("AIM" not in INSTALLED, reason="AIM is not installed")
def test_the_seed_does_not_reach_the_training_of_aim(tmp_path, monkeypatch):
    monkeypatch.setattr(service, "_new_seed", lambda: 77)
    seen = []
    monkeypatch.setattr("stg.base.BaseSynthesizer.set_seed", lambda self, seed=None: seen.append(seed))
    run = Run(tmp_path, "AIM")
    (run.input / "config.json").write_text(json.dumps({"seed": 5}))
    assert run.train() == 0, run.reason.read_text()
    assert [s for s in seen if s is not None] == []
    assert json.loads((run.model / "run_meta.json").read_text())["seed"] is None


def test_a_model_that_is_not_in_the_image_is_refused(run, monkeypatch):
    monkeypatch.delitem(DEFAULT_MODELS, "TVAE")
    assert run.train(STG_MODEL="TVAE") == 2
    assert "TVAE is not installed in this image" in run.reason.read_text()
    assert not run.model.exists()


def test_the_defaults_of_the_model_apply_without_their_descriptions(run):
    assert run.train() == 0
    config = json.loads((run.model / "run_meta.json").read_text())["config"]
    assert config["epochs"] == 2          # from config.json of the input
    assert config["pac"] == 5             # from default_configs/default_CTGAN.json
    assert not {"description", "speedup", "quality", "model_type"} & set(config)


@pytest.mark.parametrize("name", ["transform_output.csv", "checkpoint.json", "data_info.json"])
def test_a_missing_input_file_is_named(run, name):
    (run.input / name).unlink()
    assert run.train() == 2
    assert name in run.reason.read_text()
    assert not run.model.exists()


def test_an_unsupported_model_is_refused(run):
    assert run.train(STG_MODEL="Identity") == 2
    assert "CTGAN, TVAE, TabDDPM, AIM, TabDiff, AutoDiff, TabSyn" in run.reason.read_text()


@pytest.mark.parametrize("model", [p for p in MODELS if p.values[0] in service.TABLE_MODELS])
def test_a_label_reaches_a_table_model_as_text_and_comes_back_as_its_number(tmp_path, model, monkeypatch):
    """AutoDiff guesses from the type of a column if it holds labels."""
    run, seen = Run(tmp_path, model), []
    labels = ["7", "0", "12"]   # text order is not number order
    table = pd.read_csv(run.input / "transform_output.csv")
    table["g_l"] = table["g_l"].map(lambda v: int(labels[v]))
    table.to_csv(run.input / "transform_output.csv", index=False)
    fit = TableSynthesizer.fit
    monkeypatch.setattr(TableSynthesizer, "fit", lambda self, data: (seen.append(data), fit(self, data))[1])
    assert run.train() == 0, run.reason.read_text()
    assert set(seen[0]["g_l"]) == set(labels) and seen[0]["x_z"].dtype == float
    assert run.sample(STG_SAMPLES="200") == 0, run.reason.read_text()   # the output check refuses an unknown label
    samples = pd.read_csv(run.samples())
    assert samples["g_l"].dtype.kind in "if" and samples["g_l"].nunique() > 1


@pytest.mark.parametrize("model", ["TabDiff", "TabSyn"])
def test_a_run_that_would_copy_the_training_rows_is_refused(tmp_path, model):
    """With one epoch these models do not train, and their samples are copies of rows."""
    run = Run(tmp_path, model)
    (run.input / "config.json").write_text(json.dumps({"epochs": 1}))
    assert run.train() == 2
    assert "full training table" in run.reason.read_text() and not (run.model / "model.pt").exists()


def test_a_secret_in_the_config_is_refused_and_not_printed(run):
    (run.input / "config.json").write_text(json.dumps({"api_key": "sk-123"}))
    assert run.train() == 2
    assert "api_key" in run.reason.read_text() and "sk-123" not in run.reason.read_text()


@pytest.mark.parametrize("samples", ["0", "-1", "many", ""])
def test_a_wrong_number_of_samples_is_refused(run, samples):
    assert run.sample(STG_SAMPLES=samples) == 2
    assert "STG_SAMPLES" in run.reason.read_text()


def test_an_unknown_mode_is_refused(run):
    assert service.main({**run.base, "STG_MODE": "fly"}) == 2
    assert "train, sample, probe" in run.reason.read_text()


def test_a_run_never_overwrites_a_run(run):
    assert run.train() == 0
    assert run.train() == 2
    assert "already exists" in run.reason.read_text()
    assert run.sample() == 0
    assert run.sample() == 2


def _never_load(*args, **kwargs):
    raise AssertionError("the model file must not be opened")


def test_a_changed_model_file_is_refused_before_it_is_loaded(run, monkeypatch):
    assert run.train() == 0
    with open(run.model / "model.pt", "ab") as handle:
        handle.write(b"x")
    monkeypatch.setattr(torch, "load", _never_load)
    assert run.sample() == 2
    assert "SHA-256" in run.reason.read_text()


def test_the_digest_of_the_operator_is_compared_too(run, monkeypatch):
    assert run.train() == 0
    monkeypatch.setattr(torch, "load", _never_load)
    assert run.sample(STG_MODEL_SHA256="0" * 64) == 2


def test_the_model_can_come_as_an_archive(run):
    assert run.train() == 0
    archive = run.tmp / "archive"
    archive.mkdir()
    with tarfile.open(archive / "model.tar.gz", "w:gz") as tar:
        tar.add(run.model, arcname=".")
    assert run.sample(STG_MODEL_DIR=str(archive)) == 0, run.reason.read_text()
    assert run.record()["samples"] == 20
    assert [p.name for p in archive.iterdir()] == ["model.tar.gz"]


def test_broken_output_fails_the_run_with_the_column_and_the_check(run, monkeypatch):
    assert run.train() == 0
    monkeypatch.setattr("stg.tableSynthesizer.TableSynthesizer.sample",
                        lambda self, n: torch.full((n, 2), 0.516))
    assert run.sample(STG_SAMPLES="1000") == 3
    reason = run.reason.read_text()
    assert "g_l: invalid_label" in reason and "x_z: spread" in reason
    assert run.record()["synthetic_data"] is None   # there is no file
    assert not list(run.out.glob("*.csv"))
    assert {f["check"] for f in run.record()["output_check"]["failures"]} == {"invalid_label", "spread", "one_class"}


def test_a_failed_training_gives_the_reason_and_keeps_no_model(run, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("out of memory")
    monkeypatch.setattr("stg.tableSynthesizer.TableSynthesizer.fit", fail)
    assert run.train() == 1
    assert "out of memory" in run.reason.read_text()
    assert not (run.model / "model.pt").exists()


def test_extra_record_values_are_kept(run):
    assert run.train() == 0
    assert run.sample(STG_RECORD_EXTRA='{"target": "gpu-1", "usd_per_hour": "1.63"}') == 0
    assert run.record()["extra"] == {"target": "gpu-1", "usd_per_hour": "1.63"}


def test_probe_reports_the_device_and_the_network(run, capsys, monkeypatch):
    monkeypatch.setattr(service, "_outbound_is_open", lambda: False)
    assert service.main({"STG_MODE": "probe"}) == 0
    report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert report["outbound_network"] == "blocked"
    assert report["torch"] == torch.__version__ and "cuda_available" in report and "driver" in report


def test_the_module_runs_as_a_command():
    env = {k: v for k, v in os.environ.items() if not k.startswith("STG_")}
    env["PYTHONPATH"] = str(Path(service.__file__).parents[1])
    result = subprocess.run([sys.executable, "-m", "stg.service"], env={**env, "STG_MODE": "fly"},
                            capture_output=True, text=True)
    assert result.returncode == 2
    assert "train, sample, probe" in result.stderr


@pytest.mark.parametrize("name", ["service.py", "output_check.py"])
def test_the_service_names_no_cloud_provider(name):
    text = (Path(service.__file__).parent / name).read_text().lower()
    for word in ("aws", "sagemaker", "s3://", "boto", "gcp", "azure", "codas", "arn:"):
        assert word not in text, word


def _write_the_weights_again(folder):
    state = torch.load(folder / "model.pt", map_location="cpu", weights_only=False)
    for name, content in state["files"].items():
        if name.endswith(".pt"):
            buffer = io.BytesIO()
            torch.save(torch.load(io.BytesIO(content.numpy().tobytes()), weights_only=False), buffer)
            assert b"cuda:0" in buffer.getvalue()
            state["files"][name] = torch.frombuffer(bytearray(buffer.getvalue()), dtype=torch.uint8)
    torch.save(state, folder / "model.pt")
    meta = json.loads((folder / "run_meta.json").read_text())
    (folder / "run_meta.json").write_text(json.dumps({**meta, "model_sha256": _sha(folder / "model.pt")}))


@pytest.mark.parametrize("model", MODELS)
def test_a_model_from_a_gpu_can_sample_on_a_cpu(tmp_path, model, monkeypatch):
    """Train on a GPU machine, then sample on a CPU machine, which costs less."""
    run = Run(tmp_path, model)
    with monkeypatch.context() as gpu:  # the file says that each tensor was on a GPU
        gpu.setattr(torch.serialization, "location_tag", lambda storage: "cuda:0")
        assert run.train() == 0, run.reason.read_text()
        if model in ("TabDiff", "TabSyn"):  # a subprocess writes the files of the weights
            _write_the_weights_again(run.model)
    if model != "AIM":  # AIM uses only the CPU, and its file has no tensors
        assert b"cuda:0" in (run.model / "model.pt").read_bytes()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert run.sample() == 0, run.reason.read_text()


def test_a_wrong_log_level_is_invalid_input(run):
    assert run.train(STG_LOG_LEVEL="loud") == 2
    assert "STG_LOG_LEVEL" in run.reason.read_text()
    assert not run.model.exists()


def _known_range(run, limits):
    """x_z is (x - 100) / 20, and the config gives the range of x."""
    path = run.input / "checkpoint.json"
    checkpoint = json.loads(path.read_text())
    checkpoint["transformers_parameters"]["x"]["transformer_parameters"] = {"mean_": 100.0, "std_": 20.0}
    # The column has the suffix _zscore, as in the files of the transformer.
    checkpoint["transformers_parameters"]["x"]["transformed_surfixes"] = ["_zscore"]
    path.write_text(json.dumps(checkpoint))
    for name in ("transform_output.csv", "data_info.json"):
        (run.input / name).write_text((run.input / name).read_text().replace("x_z", "x_zscore"))
    (run.input / "config.json").write_text(json.dumps({"epsilon": 5, "domain": {"x": limits}}))


@pytest.mark.skipif(not AIM_AVAILABLE, reason="AIM is not installed")
def test_aim_makes_no_number_outside_a_known_range_in_original_units(tmp_path):
    run = Run(tmp_path, "AIM")
    _known_range(run, [90, 110])   # smaller than the data, so the limit has an effect
    assert run.train() == 0, run.reason.read_text()
    assert run.sample(STG_SAMPLES="500") == 0, run.reason.read_text()
    x = pd.read_csv(run.samples())["x_zscore"] * 20 + 100
    assert x.min() == pytest.approx(90, abs=1.5) and x.max() == pytest.approx(110, abs=1.5)
    assert x.between(90 - 1e-4, 110 + 1e-4).all()
    meta = json.loads((run.model / "run_meta.json").read_text())
    assert meta["config"]["domain"] == run.record()["config"]["domain"] == {"x": [90, 110]}


@pytest.mark.skipif(not AIM_AVAILABLE, reason="AIM is not installed")
def test_a_wrong_known_range_is_invalid_input(tmp_path):
    run = Run(tmp_path, "AIM")
    _known_range(run, [110, 90])
    assert run.train() == 2
    assert "low, high" in run.reason.read_text() and not (run.model / "model.pt").exists()


def test_the_name_of_the_samples_shows_the_run_the_source_and_the_version_of_the_model(run, monkeypatch):
    config = {**CONFIG["CTGAN"], "source_filename": "credit_g.csv", "output_format": "tsv"}
    (run.input / "config.json").write_text(json.dumps(config))
    monkeypatch.setattr("stg.sample_file.package_version", lambda: "0.0.9")
    assert run.train() == 0, run.reason.read_text()
    meta = json.loads((run.model / "run_meta.json").read_text())
    assert meta["config"].keys().isdisjoint({"source_filename", "output_format"})   # they are not for the model
    monkeypatch.setattr("stg.sample_file.package_version", lambda: "0.2.0")   # a newer image samples
    assert run.sample(STG_RUN_ID="s7") == 0, run.reason.read_text()
    assert re.fullmatch(r"s7_credit_g_CTGAN_20_0\.0\.9_\d{8}\.tsv", run.samples().name)
    run.out = run.tmp / "again"
    assert run.sample(STG_RUN_ID="s8", STG_OUTPUT_FORMAT="parquet") == 0, run.reason.read_text()
    assert run.samples().suffix == ".parquet" and len(pd.read_parquet(run.samples())) == 20


def test_a_sample_run_without_an_id_gets_a_unique_one(run):
    assert run.train() == 0
    ids = []
    for folder in ("a", "b"):
        run.out = run.tmp / folder
        assert run.sample(STG_RUN_ID="") == 0, run.reason.read_text()
        ids.append(run.record()["run_id"])
        assert run.samples().name.startswith(ids[-1] + "_")
    assert ids[0] and ids[0] != ids[1]


def test_a_model_of_an_earlier_version_can_still_sample(run):
    """Its run_meta.json has no source, format and version."""
    assert run.train() == 0
    path = run.model / "run_meta.json"
    meta = {k: v for k, v in json.loads(path.read_text()).items()
            if k not in ("source_filename", "output_format", "model_version")}
    path.write_text(json.dumps(meta))
    assert run.sample() == 0, run.reason.read_text()
    assert re.fullmatch(r"r1_transform_output_CTGAN_20_unknown_\d{8}\.csv", run.samples().name)


@pytest.mark.parametrize("step", ["train", "sample"])
def test_a_wrong_format_is_invalid_input(run, step):
    if step == "train":
        (run.input / "config.json").write_text(json.dumps({**CONFIG["CTGAN"], "output_format": "xlsx"}))
        assert run.train() == 2
    else:
        assert run.train() == 0 and run.sample(STG_OUTPUT_FORMAT="xlsx") == 2
    assert "csv, tsv, parquet" in run.reason.read_text()
