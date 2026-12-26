import logging
import sys
import os

import pytest

# Add src to path so we can import stg package directly
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))


# ---------------------------------------------------------------------------
# --models: run only the tests of some models (CI uses this to test only the
# models that a change touches; see tests/model_map.py)
# ---------------------------------------------------------------------------
import importlib.util as _ilu

_spec = _ilu.spec_from_file_location(
    "model_map", os.path.join(os.path.dirname(__file__), "model_map.py"))
_model_map = _ilu.module_from_spec(_spec)
sys.modules.setdefault("model_map", _model_map)
_spec.loader.exec_module(_model_map)


@pytest.fixture(autouse=True)
def _restore_the_stg_logger():
    """A test that runs main() or the service sets the log up. caplog must work in the next test."""
    stg = logging.getLogger("stg")
    level, handlers, propagate = stg.level, stg.handlers[:], stg.propagate
    yield
    stg.setLevel(level)
    stg.handlers[:], stg.propagate = handlers, propagate


def pytest_addoption(parser):
    parser.addoption(
        "--models", default=None,
        help="Comma-separated model names (or 'tooling'). Deselect every test "
             "that does not belong to one of them, including shared tests.")


def pytest_configure(config):
    value = config.getoption("--models")
    if value is None:
        return
    try:
        config._selected_models = _model_map.parse_models(value)
    except ValueError as err:
        raise pytest.UsageError(str(err))


def pytest_collection_modifyitems(config, items):
    models = getattr(config, "_selected_models", None)
    if models is None:
        return
    keep, drop = [], []
    for item in items:
        (keep if _model_map.keep_nodeid(item.nodeid, models) else drop).append(item)
    if drop:
        config.hook.pytest_deselected(items=drop)
        items[:] = keep
