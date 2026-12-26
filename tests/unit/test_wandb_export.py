"""The optional W&B export of the metrics of a run (#60)."""
import getpass
import logging
import os
import socket
import sys
import types

import pytest

from stg import wandb_export
from stg.run_metrics import Recorder

KEY = {"STG_WANDB": "1", "WANDB_API_KEY": "k" * 40}


class FakeWandb(types.ModuleType):
    def __init__(self, error=None):
        super().__init__("wandb")
        self.error, self.rows, self.exit_code, self.init_args, self.settings = error, [], None, None, None

    def Settings(self, **values):
        self.settings = values
        return values

    def init(self, **kwargs):
        if self.error:
            raise self.error
        self.init_args = kwargs
        return self

    def define_metric(self, *args, **kwargs):
        pass

    def log(self, row):
        self.rows.append(row)

    def finish(self, exit_code=None):
        self.exit_code = exit_code


@pytest.fixture
def wandb(monkeypatch):
    fake = FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", fake)
    return fake


@pytest.fixture
def recorder():
    out = Recorder()
    out.report(step=1, epoch=0, loss=0.5, phase="vae")
    out.report(step=2, epoch=1, loss=float("nan"))
    out.add_system({"time": "t", "event": "stop", "cpu_percent": 3.0})
    return out


@pytest.mark.parametrize("env, flag, expected", [
    ({"WANDB_API_KEY": "k"}, False, False),     # a key alone must not send data
    ({"STG_WANDB": "0"}, False, False), ({"STG_WANDB": "1"}, False, True), ({}, True, True)])
def test_the_export_is_on_only_if_the_user_asks_for_it(env, flag, expected):
    assert wandb_export.enabled(env, flag) is expected


def test_a_wrong_switch_is_an_error():
    with pytest.raises(ValueError, match="STG_WANDB"):
        wandb_export.enabled({"STG_WANDB": "yes"}, False)


def test_a_missing_package_is_found_before_the_training(monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", None)
    with pytest.raises(ImportError, match=r"table-synthesizers\[wandb\]"):
        wandb_export.check(KEY)


def test_a_missing_key_is_found_before_the_training(wandb, tmp_path):
    with pytest.raises(ValueError, match="WANDB_API_KEY"):
        wandb_export.check({"STG_WANDB": "1"})
    wandb_export.check({"STG_WANDB": "1", "WANDB_MODE": "offline"})
    (tmp_path / "key").write_text("from-a-file\n")
    wandb_export.check({"WANDB_API_KEY_FILE": str(tmp_path / "key")})


def test_export_sends_the_metrics_and_the_config_only(wandb, recorder):
    wandb_export.export(recorder, "run-1", "TVAE", {"model": "TVAE", "epochs": 2}, ok=True, env=KEY)
    assert wandb.init_args["name"] == "run-1" and wandb.init_args["project"] == "table-synthesizers"
    assert wandb.init_args["config"] == {"model": "TVAE", "epochs": 2}
    assert wandb.rows[0]["train/loss"] == 0.5 and wandb.rows[0]["train/step"] == 1
    assert "train/loss" not in wandb.rows[1]            # NaN has no value in the metrics files
    assert wandb.rows[2]["system/cpu_percent"] == 3.0
    assert wandb.exit_code == 0
    # W&B must not take the console, the source code, or the git state on its own.
    assert wandb.settings["console"] == "off" and wandb.settings["save_code"] is False
    assert wandb.settings["disable_git"] is True


def test_a_failed_run_is_marked_as_failed(wandb, recorder):
    wandb_export.export(recorder, "r", "TVAE", {}, ok=False, env={**KEY, "WANDB_PROJECT": "mine"})
    assert wandb.exit_code == 1


def test_an_error_of_wandb_does_not_stop_the_run(monkeypatch, recorder, caplog):
    monkeypatch.setitem(sys.modules, "wandb", FakeWandb(RuntimeError("no network")))
    with caplog.at_level(logging.WARNING, logger="stg"):
        wandb_export.export(recorder, "r", "TVAE", {}, ok=True, env=KEY)
    assert "no network" in caplog.text


def test_the_real_file_of_wandb_holds_no_private_data(recorder, tmp_path):
    """Offline mode writes the same records that W&B would get."""
    pytest.importorskip("wandb")
    env = {"WANDB_MODE": "offline", "WANDB_DIR": str(tmp_path)}
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("WANDB_MODE", "offline")
        wandb_export.export(recorder, "run-1", "TVAE", {"epochs": 2}, ok=True, env=env)
    (path,) = tmp_path.rglob("*.wandb")
    data = path.read_bytes()
    assert b"train/loss" in data and b"epochs" in data
    for private in (socket.gethostname(), getpass.getuser(), os.getcwd()):
        assert private.encode() not in data
    assert not list(tmp_path.rglob("requirements.txt"))
