"""The sandbox tests must ask for the datasets that CI sets up.

load_sandbox_datasets() names each dataset by its file name without ".csv",
and the names are case-sensitive. A name that CI does not set up makes the
test skip, and before -rs the CI log did not say why.
"""

import importlib.util
import re
import shutil
from pathlib import Path

INTEGRATION = Path(__file__).resolve().parents[1] / "integration"

# No source in setup_sandbox_datasets.py yet. Dry Bean is UCI dataset 602
# (see scripts/download_synthony_datasets.py). These tests skip in CI.
NOT_SET_UP = {"Bean"}


def _set_up():
    spec = importlib.util.spec_from_file_location(
        "setup_sandbox_datasets", INTEGRATION / "setup_sandbox_datasets.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return {Path(name).stem for name in module.DATASETS}


def _asked_for():
    asked = {}
    for path in sorted(INTEGRATION.glob("test_*.py")):
        for name in re.findall(r"run_sandbox_dataset_test\(\s*'[^']+',\s*'([^']+)'", path.read_text()):
            asked.setdefault(name, []).append(path.name)
    return asked


def test_each_dataset_that_a_test_asks_for_is_set_up():
    asked = _asked_for()
    assert asked, "found no run_sandbox_dataset_test calls"
    missing = {name: files for name, files in asked.items()
               if name not in _set_up() and name not in NOT_SET_UP}
    assert not missing, f"CI does not set up these datasets: {missing}"


def test_each_dataset_that_ci_sets_up_is_used():
    assert _set_up() <= set(_asked_for())


def test_setup_downloads_the_same_files_as_ci(tmp_path, monkeypatch):
    """A local copy (data_splits/) is a cleaned split, not the CI file (#97).

    With the cleaned Titanic split, the strict xfails for #85 and #96 pass
    and fail the run. So the setup must download on every machine.
    """
    spec = importlib.util.spec_from_file_location(
        "setup_sandbox_datasets", INTEGRATION / "setup_sandbox_datasets.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    copied = []
    monkeypatch.setattr(shutil, "copy2", lambda src, dst: copied.append(src))
    monkeypatch.setattr(module.urllib.request, "urlretrieve",
                        lambda url, dest: Path(dest).write_text(url))
    module.main(str(tmp_path))
    assert copied == []
    assert {p.name: p.read_text() for p in tmp_path.iterdir()} == module.DATASETS
