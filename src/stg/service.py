"""Train a model and keep it, or sample from a kept model. One run does one task.

The service reads and writes folders only. It needs no network and no credentials, so the
same image runs with Docker and with a job service. The caller moves the files.

Set ``STG_MODE``:

    train    read STG_INPUT_DIR, train STG_MODEL, write STG_MODEL_DIR
    sample   read STG_MODEL_DIR, write STG_SAMPLES rows to STG_OUTPUT_DIR
    probe    print the GPU, the driver and the network state as one JSON line

Optional: STG_RUN_ID, STG_OUTPUT_FORMAT (csv, tsv or parquet), STG_SOURCE_RUN_ID, STG_REASON_FILE (gets the reason for a failure),
STG_MODEL_SHA256 (the expected digest of the model file), STG_RECORD_EXTRA (a JSON object
that goes to the record), STG_LOG_LEVEL and STG_LOG_FORMAT (stg.log_setup).

Each run uses a new seed and records it, so two sample runs of one model give different rows.
A "seed" in config.json sets the seed of the training.

Exit codes: 0 success, 1 error, 2 invalid input, 3 the output check failed.

A model file is a Python pickle, so a changed file can run code. ``sample`` compares the
digest before it opens the file.
"""

import hashlib
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

from stg import log_setup, sample_file
from stg.log_setup import SECRET_KEY

MODES = ("train", "sample", "probe")
# The models that tests/test_service.py trains, saves, loads and samples.
MODELS = ("CTGAN", "TVAE", "TabDDPM", "AIM", "TabDiff", "AutoDiff", "TabSyn")
# These models take a table and not a tensor. A label goes in as text, because some of them guess
# from the type of a column if it holds labels.
TABLE_MODELS = ("TabDiff", "AutoDiff", "TabSyn")
# The noise of these models protects the training rows. A person who knows the seed can remove it.
NO_TRAINING_SEED = ("AIM",)
INPUT_FILES = ("transform_output.csv", "checkpoint.json", "data_info.json")
CONFIG_DIR = Path(__file__).resolve().parent / "default_configs"
NOT_SETTINGS = ("model", "N", "model_type", "description", "speedup", "quality", "backend")
MAX_REASON = 1000


class InvalidInput(Exception):
    """The caller gave something that cannot work. No training or sampling started."""


class OutputCheckFailed(Exception):
    """The samples are broken."""


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _describe(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return {"sha256": digest.hexdigest(), "bytes": path.stat().st_size}


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2))


def _folder(env, name):
    if not env.get(name):
        raise InvalidInput(f"Set {name}.")
    return Path(env[name])


def _extra(env):
    try:
        extra = json.loads(env.get("STG_RECORD_EXTRA") or "{}")
    except ValueError as error:
        raise InvalidInput("STG_RECORD_EXTRA is not valid JSON.") from error
    if not isinstance(extra, dict):
        raise InvalidInput("STG_RECORD_EXTRA must be a JSON object.")
    return extra


def _new_seed():
    return secrets.randbelow(2**32)   # NumPy takes no larger seed


def _new_file(path):
    if path.exists():
        raise InvalidInput(f"{path.name} already exists. A run never overwrites a run.")
    return path


def _config(model, folder):
    """The default settings of the model, then the settings of config.json in the input."""
    config = json.loads((CONFIG_DIR / f"default_{model}.json").read_text())
    path = folder / "config.json"
    if path.exists():
        own = json.loads(path.read_text())
        secrets = sorted(k for k in own if SECRET_KEY.search(str(k)))
        if secrets:
            raise InvalidInput(f"config.json must not hold secrets: {secrets}.")
        config.update(own)
    return {k: v for k, v in config.items() if k not in NOT_SETTINGS}


def _file_settings(config):
    try:
        return sample_file.settings(config)
    except ValueError as error:
        raise InvalidInput(str(error)) from error


def _samples_name(meta, count, day, run_id=None, form=None):
    """The file with the samples. An earlier version did not record the source, the format and the version."""
    try:
        return sample_file.name(run_id or meta["run_id"] or uuid.uuid4().hex, meta.get("source_filename"),
                                meta["model"], count, meta.get("model_version", "unknown"), day,
                                form or meta.get("output_format", "csv"))
    except ValueError as error:
        raise InvalidInput(str(error)) from error


def _with_text_labels(table, reference):
    labels = [name for name, facts in reference["columns"].items() if facts["kind"] == "categorical"]
    numbers = [name for name in table.columns if name not in labels]
    return table.astype({**dict.fromkeys(labels, str), **dict.fromkeys(numbers, float)})


def _sampled_table(synthesizer, meta, count):
    """The samples, with the columns and the label numbers of the training input."""
    import pandas as pd

    if meta["model"] in TABLE_MODELS:
        table = synthesizer.sample(count, return_dataframe=True)[meta["columns"]]
        return table.apply(pd.to_numeric, errors="coerce")   # the output check finds a value that is not a number
    return pd.DataFrame(synthesizer.sample(count).detach().cpu().numpy(), columns=meta["columns"])


# ---- train -----------------------------------------------------------------

def train(env):
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader

    from stg.output_check import reference
    from stg.private_table import domain_in_table_units
    from stg.run_metrics import Recorder, SystemMonitor
    from stg.tableSynthesizer import DEFAULT_MODELS, TableSynthesizer

    model, source, target = env.get("STG_MODEL"), _folder(env, "STG_INPUT_DIR"), _folder(env, "STG_MODEL_DIR")
    if model not in MODELS:
        raise InvalidInput(f"The service does not support the model {model!r}. Use one of: {', '.join(MODELS)}.")
    if model not in DEFAULT_MODELS:
        raise InvalidInput(f"{model} is not installed in this image.")
    missing = [name for name in INPUT_FILES if not (source / name).is_file()]
    if missing:
        raise InvalidInput(f"The input folder has no {', '.join(missing)}.")
    _new_file(target / "model.pt")
    config, source_filename, output_format = _file_settings(_config(model, source))
    extra = _extra(env)
    data_info = json.loads((source / "data_info.json").read_text())
    transformers = json.loads((source / "checkpoint.json").read_text())["transformers_parameters"]
    columns = [c + s for c, p in transformers.items() for s in p["transformed_surfixes"]]
    table = pd.read_csv(source / "transform_output.csv")
    if table.empty or list(table.columns) != columns:
        raise InvalidInput("transform_output.csv has no rows, or its columns are not those of checkpoint.json.")
    try:
        rows = torch.tensor(table.values.astype("float32"))
    except ValueError as error:
        raise InvalidInput("transform_output.csv has values that are not numbers.") from error
    try:
        settings = domain_in_table_units(config, transformers)
    except ValueError as error:
        raise InvalidInput(str(error)) from error
    names = [*INPUT_FILES, *(["config.json"] if (source / "config.json").exists() else [])]
    meta = {"run_id": env.get("STG_RUN_ID"), "model": model, "config": config, "data_info": data_info,
            "columns": columns, "rows": len(table), "inputs": {n: _describe(source / n) for n in names},
            "reference": reference(table, data_info), "extra": extra, "started_at": _now(),
            "source_filename": source_filename, "output_format": output_format,
            "model_version": sample_file.package_version()}
    _samples_name(meta, 10**12, datetime.now(timezone.utc))   # a name that is too long must stop before the training

    synthesizer, recorder = TableSynthesizer(model, settings, data_info), Recorder()
    synthesizer.model.set_recorder(recorder)
    meta["seed"] = None
    if model not in NO_TRAINING_SEED:
        meta["seed"] = _new_seed() if config.get("seed") is None else config["seed"]
        synthesizer.model.set_seed(meta["seed"])
    with SystemMonitor(recorder, path=os.getcwd()):
        synthesizer.fit(_with_text_labels(table, meta["reference"]) if model in TABLE_MODELS
                        else DataLoader(rows, batch_size=32, shuffle=True))
    copies = synthesizer.model._rows_in_saved_model()
    if copies:
        raise InvalidInput(f"With this input and these settings, the {model} model file would hold {copies}.")

    (target / "metrics").mkdir(parents=True, exist_ok=True)
    (target / "metrics" / "train.jsonl").write_bytes(recorder.train_jsonl())
    (target / "metrics" / "system.jsonl").write_bytes(recorder.system_jsonl())
    torch.save(synthesizer.get_checkpoint(), target / "model.pt")
    meta.update(finished_at=_now(), model_sha256=_describe(target / "model.pt")["sha256"])
    _write_json(target / "run_meta.json", meta)


# ---- sample ----------------------------------------------------------------

def _samples(env):
    text = env.get("STG_SAMPLES", "")
    if not text.isdigit() or int(text) < 1:
        raise InvalidInput(f"STG_SAMPLES must be a whole number above 0, not {text!r}.")
    return int(text)


def _trusted_meta(folder, expected):
    """run_meta.json, after the digest of the model file is compared with it."""
    if not (folder / "model.pt").is_file() or not (folder / "run_meta.json").is_file():
        raise InvalidInput("The model folder has no model.pt or no run_meta.json.")
    meta = json.loads((folder / "run_meta.json").read_text())
    actual = _describe(folder / "model.pt")["sha256"]
    if actual != meta["model_sha256"] or (expected and actual != expected):
        raise InvalidInput("The SHA-256 of model.pt is not the value of the training run. "
                           "The file changed, so it is not opened.")
    if meta["model"] not in MODELS:
        raise InvalidInput(f"The service does not support the model {meta['model']!r}.")
    return meta


def sample(env):
    count, source, target = _samples(env), _folder(env, "STG_MODEL_DIR"), _folder(env, "STG_OUTPUT_DIR")
    extra = _extra(env)
    _new_file(target / "run.json")
    with tempfile.TemporaryDirectory() as unpacked:
        if (source / "model.tar.gz").is_file():
            with tarfile.open(source / "model.tar.gz") as archive:
                archive.extractall(unpacked, filter="data")
            source = Path(unpacked)
        _sample(env, count, source, target, extra)


def _sample(env, count, source, target, extra):
    from stg.output_check import check
    from stg.tableSynthesizer import TableSynthesizer

    meta, seed = _trusted_meta(source, env.get("STG_MODEL_SHA256")), _new_seed()
    run_id = env.get("STG_RUN_ID") or uuid.uuid4().hex   # a unique ID, because the file name has it
    form = env.get("STG_OUTPUT_FORMAT") or meta.get("output_format", "csv")
    form = _file_settings({"output_format": form})[2]
    name = _samples_name(meta, count, datetime.now(timezone.utc), run_id, form)
    record = {"run_id": run_id, "synthetic_data": None, "source_filename": meta.get("source_filename"),
              "model_version": meta.get("model_version"), "source_run_id": env.get("STG_SOURCE_RUN_ID") or meta["run_id"],
              "model": meta["model"], "model_sha256": meta["model_sha256"], "samples": count,
              "inputs": meta["inputs"], "config": meta["config"], "seed": seed,
              "training": {**{k: meta[k] for k in ("started_at", "finished_at", "rows", "extra")},
                           "seed": meta.get("seed")},   # an earlier version did not record it
              "extra": extra, "started_at": _now()}
    synthesizer = TableSynthesizer(meta["model"], meta["config"], meta["data_info"])
    synthesizer.load_checkpoint(source / "model.pt")
    synthesizer.model.set_seed(seed)   # after the load, because a model file can hold the seed of its training
    table = _sampled_table(synthesizer, meta, count)

    result = check(table, meta["reference"], count)
    target.mkdir(parents=True, exist_ok=True)
    record.update(output_check=result, outputs={})
    if not result["failures"]:
        (target / name).write_bytes(sample_file.to_bytes(table, form))
        record["synthetic_data"] = name
        record["outputs"][name] = {**_describe(target / name), "rows": len(table)}
    shutil.copytree(source / "metrics", target / "metrics", dirs_exist_ok=True)
    record["finished_at"] = _now()
    _write_json(target / "run.json", record)
    if result["failures"]:
        raise OutputCheckFailed("The output check failed. " + "; ".join(
            f"{f['column'] or 'table'}: {f['check']} ({f['detail']})" for f in result["failures"]))


# ---- probe -----------------------------------------------------------------

def _outbound_is_open():
    try:
        socket.create_connection(("1.1.1.1", 443), timeout=5).close()
        return True
    except OSError:
        return False


def _driver():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30)
        return out.stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        return None


def probe(env):
    import torch

    available = torch.cuda.is_available()
    report = {"torch": torch.__version__, "cuda_build": torch.version.cuda, "cuda_available": available,
              "driver": _driver(), "outbound_network": "open" if _outbound_is_open() else "blocked"}
    if available:
        report["cuda_sum"] = float(torch.ones(1000, device="cuda").sum())  # the GPU can compute
    print(json.dumps(report), flush=True)


# ---- command ---------------------------------------------------------------

def main(env=None):
    env = os.environ if env is None else env
    mode = env.get("STG_MODE")
    try:
        if mode not in MODES:
            raise InvalidInput(f"STG_MODE must be one of: {', '.join(MODES)}. It is {mode!r}.")
        try:
            log_setup.setup(env)
        except ValueError as error:
            raise InvalidInput(str(error)) from error
        {"train": train, "sample": sample, "probe": probe}[mode](env)
        return 0
    except InvalidInput as error:
        code, reason = 2, str(error)
    except OutputCheckFailed as error:
        code, reason = 3, str(error)
    except Exception as error:
        traceback.print_exc()
        code, reason = 1, f"{type(error).__name__}: {error}"
    print(f"error: {reason}", file=sys.stderr)
    if env.get("STG_REASON_FILE"):
        path = Path(env["STG_REASON_FILE"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(reason[:MAX_REASON])
    return code


if __name__ == "__main__":
    sys.exit(main())
