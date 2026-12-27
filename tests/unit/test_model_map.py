"""Tests for tests/model_map.py: which tests and CI runs belong to which model."""

import importlib.util
import os
import sys

import pytest

_PATH = os.path.join(os.path.dirname(__file__), "..", "model_map.py")
_spec = importlib.util.spec_from_file_location("model_map", _PATH)
model_map = importlib.util.module_from_spec(_spec)
sys.modules["model_map"] = model_map
_spec.loader.exec_module(model_map)


@pytest.mark.parametrize(
    "nodeid,expected",
    [
        ("tests/unit/test_patectgan.py::test_fit", "PATECTGAN"),
        ("tests/unit/test_ctgan.py::test_fit", "CTGAN"),
        ("tests/unit/test_dpcart.py::test_fit", "DPCART"),
        ("tests/integration/test_cart_integration.py::test_x", "CART"),
        ("tests/integration/test_edge_cases.py::TestTiny::test_fit[TabDiff0]", "TabDiff"),
        ("tests/integration/test_edge_cases.py::TestTiny::test_fit[PATECTGAN]", "PATECTGAN"),
        ("tests/integration/test_edge_cases.py::TestTiny::test_fit[TVAE1]", "TVAE"),
        ("tests/integration/test_models_comprehensive.py::test_m[CTGAN-adult]", "CTGAN"),
        ("tests/unit/test_base_codec.py::test_order", None),
        ("tests/unit/test_env_check.py::test_x", "tooling"),
        # a mapped module wins over model names inside its parametrize ids
        ("tests/unit/test_model_map.py::test_x[tests/unit/test_ctgan.py::t-CTGAN]", "tooling"),
        ("tests/unit/test_cart.py::test_x[DPCART]", "CART"),
        ("tests/integration/test_edge_cases.py::TestTiny::test_fit[VAE]", None),
    ],
)
def test_model_for_nodeid(nodeid, expected):
    assert model_map.model_for_nodeid(nodeid) == expected


@pytest.mark.parametrize(
    "files,scope,models",
    [
        (["src/stg/TabDiff/tabdiff_synthesizer.py"], "models", ["TabDiff"]),
        (["src/stg/TabDiff/TabDiff_repo/tabdiff/trainer.py"], "models", ["TabDiff"]),
        (["src/stg/identity/identity.py"], "models", ["Identity"]),
        (["src/stg/CTGAN/ctgan.py", "tests/unit/test_aim.py"], "models", ["AIM", "CTGAN"]),
        (["tests/integration/test_patectgan_integration.py"], "models", ["PATECTGAN"]),
        (["src/stg/base.py"], "full", []),
        (["src/stg/default_configs/default_CTGAN.json"], "full", []),
        (["src/stg/CTGAN/ctgan.py", "requirements.txt"], "full", []),
        (["docker/Dockerfile.gpu"], "full", []),
        (["setup.cfg"], "full", []),
        (["main.py"], "full", []),
        (["tests/conftest.py"], "full", []),
        (["tests/model_map.py"], "full", []),
        (["tests/integration/test_edge_cases.py"], "full", []),
        (["tests/unit/test_base_codec.py"], "full", []),
        ([".github/workflows/ci-cd.yaml"], "full", []),
        (["scripts/env_check.py"], "models", ["tooling"]),
        (["tests/unit/test_env_check.py", "src/stg/AIM/AIM.py"], "models", ["AIM", "tooling"]),
        (["README.md", "docs/README.md"], "none", []),
        ([".github/workflows/slack-notify.yml"], "models", ["tooling"]),
        ([], "none", []),
    ],
)
def test_select(files, scope, models):
    assert model_map.select(files) == (scope, models)


def test_keep_nodeid():
    keep = model_map.keep_nodeid
    assert keep("tests/unit/test_cart.py::test_a", {"CART"})
    assert not keep("tests/unit/test_dpcart.py::test_a", {"CART"})
    assert not keep("tests/unit/test_base_codec.py::test_a", {"CART"})   # shared test
    assert keep("tests/integration/test_edge_cases.py::T::test[CART1]", {"CART"})
    assert not keep("tests/integration/test_edge_cases.py::T::test[DPCART]", {"CART"})


def test_parse_models_rejects_unknown_names():
    assert model_map.parse_models("CART, TabDiff") == {"CART", "TabDiff"}
    assert model_map.parse_models("tooling") == {"tooling"}
    with pytest.raises(ValueError, match="Unknown model"):
        model_map.parse_models("CART,Nope")


@pytest.mark.parametrize(
    "files,expected",
    [
        (["src/stg/CTGAN/ctgan.py"], ["scope=models", "models=CTGAN", "heavy=true"]),
        (["scripts/env_check.py"], ["scope=models", "models=tooling", "heavy=false"]),
        ([".github/rulesets/main.json"], ["scope=models", "models=tooling", "heavy=false"]),
        (["tests/unit/test_ruleset.py"], ["scope=models", "models=tooling", "heavy=false"]),
        (["src/stg/base.py"], ["scope=full", "models=", "heavy=true"]),
        (["README.md"], ["scope=none", "models=", "heavy=false"]),
    ],
)
def test_github_outputs(files, expected):
    assert model_map.github_outputs(files) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("", ["scope=full", "models=", "heavy=true"]),
        ("  ", ["scope=full", "models=", "heavy=true"]),
        ("TVAE, CTGAN", ["scope=models", "models=TVAE,CTGAN", "heavy=true"]),
        ("CTGAN,TVAE,CTGAN", ["scope=models", "models=TVAE,CTGAN", "heavy=true"]),
    ],
)
def test_manual_outputs(text, expected):
    """A manual run tests the named models, or every model if none are named."""
    assert model_map.manual_outputs(text) == expected


def test_manual_outputs_rejects_unknown_names():
    with pytest.raises(ValueError, match="CTGANN"):
        model_map.manual_outputs("CTGANN")


@pytest.mark.parametrize(
    "scope,models,heavy,expected",
    [
        ("full", "", "true", "synthcity=ARF,NFlow,BayesianNetwork,GREAT"),
        ("models", "CTGAN,GREAT,ARF", "true", "synthcity=ARF,GREAT"),
        ("models", "CTGAN", "true", "synthcity="),
        ("models", "tooling", "false", "synthcity="),
        ("full", "", "false", "synthcity="),
        ("none", "", "false", "synthcity="),
    ],
)
def test_group_output_selects_the_models_of_one_group(scope, models, heavy, expected):
    assert model_map.group_output("synthcity", scope, models, heavy) == expected
