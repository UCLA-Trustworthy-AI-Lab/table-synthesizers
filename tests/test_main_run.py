"""main.py trains one model and writes one run folder with a manifest."""

import csv
import json
import os
import random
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


def test_writes_one_run_folder_with_a_manifest(run_inputs):
    tmp, config, data = run_inputs
    result = _run(config, data, tmp / "out", STG_RUN_ID="r1")
    assert result.returncode == 0, result.stderr
    run = tmp / "out" / "Identity" / "r1"
    rows = (run / "synthetic_data.csv").read_text().strip().splitlines()
    assert len(rows) == 1 + 7
    assert json.loads((run / "config.json").read_text()) == {"model": "Identity", "N": 7}
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["run_id"] == "r1"
    assert manifest["model"] == "Identity"
    assert manifest["storage"] == "local"
    assert manifest["outputs"]["synthetic_data.csv"]["rows"] == 7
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
