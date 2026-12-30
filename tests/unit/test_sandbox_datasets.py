"""The sandbox tests must ask for the datasets that CI sets up.

load_sandbox_datasets() names each dataset by its file name without ".csv",
and the names are case-sensitive. A name that CI does not set up makes the
test skip, and before -rs the CI log did not say why.
"""

import importlib.util
import io
import re
import shutil
import zipfile
from pathlib import Path

INTEGRATION = Path(__file__).resolve().parents[1] / "integration"

# Datasets that a test asks for, but that the setup does not download yet.
NOT_SET_UP = set()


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

    The cleaned Titanic split has no missing values. With it, the strict xfail of PATECTGAN passes and the
    SMOTE test finds no error (#96), and both fail the run. So the setup must download on every machine.
    """
    spec = importlib.util.spec_from_file_location(
        "setup_sandbox_datasets", INTEGRATION / "setup_sandbox_datasets.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    copied = []
    monkeypatch.setattr(shutil, "copy2", lambda src, dst: copied.append(src))
    monkeypatch.setattr(module.urllib.request, "urlretrieve", _fake_download(module))
    module.main(str(tmp_path))
    assert copied == []
    files = {p.name: p.read_text() for p in tmp_path.iterdir()}
    assert sorted(files) == sorted(module.DATASETS)
    for name, url in module.DATASETS.items():
        if name not in module.ARFF_IN_ZIP:
            assert files[name] == url


_ARFF = """% comment
@RELATION beans
@ATTRIBUTE Area\tINTEGER
@ATTRIBUTE roundness\tREAL
@ATTRIBUTE Class\t{SEKER, BOMBAY}

@DATA
28395,0.958,SEKER
% comment inside the data
114004,0.873,BOMBAY
"""


def _fake_download(module):
    """Write the URL as the file. For a zip, write a zip with a small ARFF."""
    def download(url, dest):
        name = next(n for n, u in module.DATASETS.items() if u == url)
        if name in module.ARFF_IN_ZIP:
            with zipfile.ZipFile(dest, "w") as archive:
                archive.writestr(module.ARFF_IN_ZIP[name], _ARFF)
        else:
            Path(dest).write_text(url)
    return download


def _load_setup():
    spec = importlib.util.spec_from_file_location(
        "setup_sandbox_datasets", INTEGRATION / "setup_sandbox_datasets.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_setup_converts_the_bean_arff_in_the_uci_zip_to_csv(tmp_path, monkeypatch):
    """Dry Bean (UCI 602) comes only as a zip with ARFF, XLSX and TXT files."""
    module = _load_setup()
    monkeypatch.setattr(module.urllib.request, "urlretrieve", _fake_download(module))
    module.main(str(tmp_path))
    assert (tmp_path / "Bean.csv").read_text().splitlines() == [
        "Area,roundness,Class", "28395,0.958,SEKER", "114004,0.873,BOMBAY"]
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(module.DATASETS)


def test_a_failed_bean_download_leaves_no_file(tmp_path, monkeypatch):
    """A partial Bean.csv would make each later setup skip the download."""
    module = _load_setup()
    def broken(url, dest):
        Path(dest).write_bytes(b"not a zip")
    monkeypatch.setattr(module.urllib.request, "urlretrieve", broken)
    module.main(str(tmp_path))
    assert not (tmp_path / "Bean.csv").exists()
    assert [p.name for p in tmp_path.iterdir() if "Bean" in p.name] == []


def test_the_quality_table_has_its_own_folder(tmp_path, monkeypatch):
    """Some sandbox tests read each CSV of the sandbox folder, so credit-g is not there (#45)."""
    module = _load_setup()
    arff = b"@relation c\n@attribute 'purpose' {'new car', tv}\n@attribute 'age' real\n@data\n'new car',30\n"
    monkeypatch.setattr(module.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(arff))
    module.quality_data(str(tmp_path))
    assert [p.name for p in tmp_path.iterdir()] == ["credit-g.csv"]
    assert (tmp_path / "credit-g.csv").read_text().splitlines() == ["'purpose','age'", "'new car',30"]


def test_a_failed_quality_download_leaves_no_file(tmp_path, monkeypatch):
    module = _load_setup()

    def fail(url, timeout):
        raise OSError("no network")
    monkeypatch.setattr(module.urllib.request, "urlopen", fail)
    module.quality_data(str(tmp_path))
    assert list(tmp_path.iterdir()) == []
