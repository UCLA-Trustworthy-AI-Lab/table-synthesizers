"""The name and the format of the file with the samples of a run.

    {run_id}_{source_filename}_{model}_{number of samples}_{model_version}_{date}.{csv|tsv|parquet}

config.json can have ``source_filename`` (the name of the original table) and ``output_format``.
The date is the UTC day of the sampling. ``model_version`` is the version of this package at the training.
A part can contain "_", so do not split the name. Read the parts from manifest.json or run.json.
"""

import io
import re
from pathlib import Path

FORMATS = ("csv", "tsv", "parquet")
DEFAULT_SOURCE = "transform_output"
MAX_NAME = 255   # bytes, the limit of the usual file systems


def settings(config):
    """(the config without the settings of the file, source_filename, format)."""
    form = str(config.get("output_format", "csv")).lower()
    if form not in FORMATS:
        raise ValueError(f"output_format must be one of: {', '.join(FORMATS)}. It is {config['output_format']!r}.")
    rest = {k: v for k, v in config.items() if k not in ("source_filename", "output_format")}
    return rest, config.get("source_filename"), form


def package_version():
    """setup.cfg of the checkout, because the images run a mounted checkout. If not, the installed version."""
    setup = Path(__file__).resolve().parents[2] / "setup.cfg"
    if setup.is_file():
        found = re.search(r"^name = table-synthesizers\nversion = (\S+)", setup.read_text(), re.M)
        if found:
            return found.group(1)
    from importlib import metadata
    try:
        return metadata.version("table-synthesizers")
    except metadata.PackageNotFoundError:
        return "unknown"


def _safe(text):
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(text)).strip("-.")


def _source(source):
    """The name of the table, from a file name, a path or a URI."""
    if source is None or source == "":
        return DEFAULT_SOURCE
    part = ""
    if isinstance(source, str):
        base = re.split(r"[/\\]", source)[-1]
        part = _safe(re.sub(rf"\.({'|'.join(FORMATS)})$", "", base, flags=re.I))
    if not part:
        raise ValueError(f"source_filename must be the name of a table, for example insurance.csv. It is {source!r}.")
    return part


def name(run_id, source, model, rows, version, day, form="csv"):
    parts = [_safe(run_id), _source(source), _safe(model), str(rows), _safe(version), f"{day:%Y%m%d}"]
    result = "_".join(parts) + f".{form}"
    if len(result) > MAX_NAME:
        raise ValueError(f"The name of the output file has {len(result)} characters, and the limit is {MAX_NAME}. "
                         "Use a shorter source_filename or run ID.")
    return result


def to_bytes(table, form):
    if form == "parquet":
        buffer = io.BytesIO()
        table.to_parquet(buffer, index=False)
        return buffer.getvalue()
    return table.to_csv(index=False, sep="\t" if form == "tsv" else ",").encode("utf-8")


def from_bytes(data, filename):
    import pandas as pd

    form = filename.rsplit(".", 1)[-1]
    if form == "parquet":
        return pd.read_parquet(io.BytesIO(data))
    return pd.read_csv(io.BytesIO(data), sep="\t" if form == "tsv" else ",")
