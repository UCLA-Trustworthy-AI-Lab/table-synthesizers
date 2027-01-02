"""The default settings of the models ship in the package, so a pip install has them (#125)."""
import configparser
from pathlib import Path

import pytest

import stg
from stg import service

PACKAGE = Path(stg.__file__).resolve().parent
LENGTH = {"CTGAN": "epochs", "TVAE": "epochs", "TabDDPM": "steps",
          "TabDiff": "epochs", "AutoDiff": "n_epochs", "TabSyn": "epochs"}   # the setting for the length of the training


@pytest.mark.parametrize("model", service.MODELS)
def test_the_service_reads_its_defaults_from_the_package(model, tmp_path):
    assert PACKAGE in service.CONFIG_DIR.resolve().parents
    config = service._config(model, tmp_path)
    if model == "AIM":   # its file has descriptions only
        assert config == {}
    else:
        assert config[LENGTH[model]] > 0


def test_the_wheel_holds_each_default_file():
    setup = configparser.ConfigParser()
    setup.read(Path(__file__).resolve().parents[2] / "setup.cfg")
    shipped = {p for pattern in setup["options.package_data"].get("stg", "").split() for p in PACKAGE.glob(pattern)}
    present = set(service.CONFIG_DIR.glob("*.json"))
    assert present and present <= shipped
