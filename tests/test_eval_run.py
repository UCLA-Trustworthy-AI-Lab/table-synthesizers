"""STG_TASK=eval compares a finished run with a holdout table (#60)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

MAIN = Path(__file__).resolve().parents[1] / "main.py"
KINDS = {"x": ("_zscore", "continuous"), "y": ("_zscore", "continuous"), "c": ("_classLabels", "categorical")}


def _table(rows, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=rows)
    return pd.DataFrame({"x_zscore": x, "y_zscore": -x + rng.normal(0, 0.1, rows),
                         "c_classLabels": (x > 0).astype(int)})


def _main(**extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("STG_", "EVAL_"))}
    return subprocess.run([sys.executable, str(MAIN)], env={**env, **{k: str(v) for k, v in extra.items()}},
                          capture_output=True, text=True)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """One Identity run: its output is a copy of training rows."""
    tmp = tmp_path_factory.mktemp("eval")
    data = tmp / "in"
    data.mkdir()
    train = _table(300, 0)
    train.to_csv(data / "transform_output.csv", index=False)
    shares = train["c_classLabels"].value_counts(normalize=True).sort_index().tolist()
    info = {c: {"original_dtype": k, "start_idx": i, "end_idx": i + 1, "transformed_dtypes": {c + s: k},
                "empirical_dist": shares if k == "categorical" else []} for i, (c, (s, k)) in enumerate(KINDS.items())}
    (data / "data_info.json").write_text(json.dumps({"transform_info": info, "encoded_width": 3}))
    (data / "checkpoint.json").write_text(json.dumps(
        {"transformers_parameters": {c: {"transformed_surfixes": [s]} for c, (s, _) in KINDS.items()}}))
    (tmp / "config.json").write_text(json.dumps({"model": "Identity", "N": 200}))
    _table(200, 1).to_csv(tmp / "holdout.csv", index=False)
    result = _main(SYNTHESIZER_CONFIG_PATH=tmp / "config.json", TRANSFORMED_DATA_PATH=data,
                   SYNTHESIZER_OUTPUT_PATH=tmp / "out", STG_RUN_ID="r1")
    assert result.returncode == 0, result.stderr
    return tmp, data, tmp / "out" / "Identity" / "r1"


@pytest.fixture
def run(trained):
    tmp, data, folder = trained
    (folder / "metrics" / "eval.json").unlink(missing_ok=True)
    return folder, {"STG_TASK": "eval", "STG_EVAL_RUN": folder, "TRANSFORMED_DATA_PATH": data,
                    "EVAL_DATA_URI": tmp / "holdout.csv"}


def test_eval_writes_one_file_and_changes_nothing_else(run):
    folder, env = run
    before = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    result = _main(**env, STG_EVAL_TARGET="c")
    assert result.returncode == 0, result.stderr
    out = json.loads((folder / "metrics" / "eval.json").read_text())
    assert out["model"] == "Identity" and out["run_id"] == "r1"
    assert out["privacy"]["exact_copy_rate"] == 1 and out["privacy"]["exact_copy_rate_holdout"] == 0
    assert out["utility"]["tstr"]["f1_macro"] > 0.9
    assert out["model_has_privacy_guarantee"] is False and "not differentially private" in out["note"]
    samples = json.loads((folder / "manifest.json").read_text())["synthetic_data"]
    assert set(out["files"]) == {"manifest.json", samples, "transform_output.csv",
                                 "data_info.json", "holdout"}
    assert {p: p.read_bytes() for p in before} == before
    again = _main(**env)
    assert again.returncode != 0 and "already exists" in again.stderr


@pytest.mark.parametrize("change, message", [
    ({"EVAL_DATA_URI": None}, "EVAL_DATA_URI"),
    ({"EVAL_DATA_URI": "train"}, "is the training table"),
    ({"STG_REQUIRE_OBJECT_STORAGE": "1"}, "STG_REQUIRE_OBJECT_STORAGE"),
    ({"STG_TASK": "evaluate"}, "STG_TASK"),
    ({"STG_EVAL_TARGET": "nope"}, "STG_EVAL_TARGET")])
def test_wrong_settings_stop_and_write_nothing(run, change, message):
    folder, env = run
    env = {**env, **change}
    if env["EVAL_DATA_URI"] == "train":
        env["EVAL_DATA_URI"] = Path(env["TRANSFORMED_DATA_PATH"]) / "transform_output.csv"
    result = _main(**{k: v for k, v in env.items() if v is not None})
    assert result.returncode != 0 and message in result.stderr
    assert not (folder / "metrics" / "eval.json").exists()


def test_files_of_another_run_are_refused(run, tmp_path):
    folder, env = run
    for name in ("transform_output.csv", "data_info.json"):
        (tmp_path / name).write_bytes((Path(env["TRANSFORMED_DATA_PATH"]) / name).read_bytes())
    _table(300, 9).to_csv(tmp_path / "transform_output.csv", index=False)
    result = _main(**{**env, "TRANSFORMED_DATA_PATH": tmp_path})
    assert result.returncode != 0 and "SHA-256" in result.stderr


def test_a_run_with_no_manifest_is_refused(run, tmp_path):
    result = _main(**{**run[1], "STG_EVAL_RUN": tmp_path})
    assert result.returncode != 0 and "manifest.json not found" in result.stderr


@pytest.mark.parametrize("form", ["old", "tsv", "parquet"])
def test_eval_reads_each_format_and_a_run_of_an_earlier_version(run, tmp_path, form):
    """An earlier version always wrote synthetic_data.csv, and its manifest does not give the name."""
    import hashlib

    from stg import sample_file
    folder, env = run
    manifest = json.loads((folder / "manifest.json").read_text())
    old = manifest.pop("synthetic_data")
    name = "synthetic_data.csv" if form == "old" else f"r1_x.{form}"
    data = sample_file.to_bytes(pd.read_csv(folder / old), "csv" if form == "old" else form)
    (tmp_path / name).write_bytes(data)
    manifest["outputs"][name] = {"sha256": hashlib.sha256(data).hexdigest()}
    if form != "old":
        manifest["synthetic_data"] = name
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    result = _main(**{**env, "STG_EVAL_RUN": tmp_path})
    assert result.returncode == 0, result.stderr
    assert json.loads((tmp_path / "metrics" / "eval.json").read_text())["privacy"]["exact_copy_rate"] == 1


def test_eval_finds_the_copies_in_a_parquet_file_of_main(run, tmp_path):
    """The samples are float32 there, and the training table is float64."""
    folder, env = run
    (tmp_path / "config.json").write_text(json.dumps({"model": "Identity", "N": 200, "output_format": "parquet"}))
    result = _main(SYNTHESIZER_CONFIG_PATH=tmp_path / "config.json", TRANSFORMED_DATA_PATH=env["TRANSFORMED_DATA_PATH"],
                   SYNTHESIZER_OUTPUT_PATH=tmp_path / "out", STG_RUN_ID="pq")
    assert result.returncode == 0, result.stderr
    done = tmp_path / "out" / "Identity" / "pq"
    result = _main(**{**env, "STG_EVAL_RUN": done})
    assert result.returncode == 0, result.stderr
    assert json.loads((done / "metrics" / "eval.json").read_text())["privacy"]["exact_copy_rate"] == 1
