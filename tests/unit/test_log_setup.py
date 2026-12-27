"""The log setup of a run: level, format, and no secrets (#60)."""
import io
import json
import logging
import sys
import types

import pytest

from stg import log_setup


def _lines(env, write):
    out = io.StringIO()
    log_setup.setup(env, out)
    write(logging.getLogger("stg.CTGAN.ctgan"))
    return out.getvalue().splitlines()


def test_info_messages_are_shown_by_default():
    (line,) = _lines({}, lambda log: (log.info("epoch %d", 3), log.debug("hidden")))
    assert "INFO" in line and "stg.CTGAN.ctgan" in line and line.endswith("epoch 3")


def test_level_from_the_environment():
    assert _lines({"STG_LOG_LEVEL": "error"}, lambda log: log.warning("w")) == []
    assert len(_lines({"STG_LOG_LEVEL": "DEBUG"}, lambda log: log.debug("d"))) == 1


def test_json_gives_one_object_for_each_message():
    def write(log):
        log.warning("two\nlines")
        try:
            1 / 0
        except ZeroDivisionError:
            log.exception("failed")

    first, second = map(json.loads, _lines({"STG_LOG_FORMAT": "json"}, write))
    assert first["level"] == "WARNING" and first["message"] == "two\nlines"
    assert first["logger"] == "stg.CTGAN.ctgan" and first["time"].endswith("Z")
    assert "ZeroDivisionError" in second["exception"]


@pytest.mark.parametrize("env", [{"STG_LOG_LEVEL": "loud"}, {"STG_LOG_FORMAT": "xml"}])
def test_a_wrong_value_is_an_error(env):
    with pytest.raises(ValueError, match=next(iter(env))):
        log_setup.setup(env, io.StringIO())


@pytest.mark.parametrize("fmt", ["text", "json"])
def test_secret_values_are_masked(fmt, tmp_path):
    (tmp_path / "key").write_text("sk-from-a-file\n")
    env = {"STG_LOG_FORMAT": fmt, "OPENAI_API_KEY": 'sk-"quoted"-key', "AWS_SECRET_ACCESS_KEY_FILE": str(tmp_path / "key"),
           "SHORT_TOKEN": "1", "STG_RUN_ID": "run-number-1"}

    def write(log):
        log.info("keys %s %s in run-number-1", 'sk-"quoted"-key', "sk-from-a-file")
        try:
            raise RuntimeError("refused " + env["OPENAI_API_KEY"])
        except RuntimeError:
            log.exception("failed")

    text = "\n".join(_lines(env, write))
    assert "quoted" not in text and "sk-from-a-file" not in text
    assert text.count("***") == 3 and "run-number-1" in text


def test_a_second_setup_does_not_repeat_the_messages():
    log_setup.setup({}, io.StringIO())
    assert len(_lines({}, lambda log: log.info("one"))) == 1


def test_a_handler_of_another_library_does_not_repeat_the_messages():
    """A library calls logging.basicConfig(), so each line was in the log two times."""
    other = io.StringIO()
    handler = logging.StreamHandler(other)
    logging.getLogger().addHandler(handler)
    try:
        assert len(_lines({}, lambda log: log.info("one"))) == 1
    finally:
        logging.getLogger().removeHandler(handler)
    assert other.getvalue() == ""


def test_synthcity_messages_use_the_same_format(monkeypatch):
    loguru = pytest.importorskip("loguru")
    monkeypatch.setitem(sys.modules, "synthcity", types.ModuleType("synthcity"))
    try:
        (line,) = _lines({"STG_LOG_FORMAT": "json"}, lambda log: loguru.logger.warning("from synthcity"))
        assert json.loads(line)["message"].strip() == "from synthcity"
    finally:
        loguru.logger.remove()
