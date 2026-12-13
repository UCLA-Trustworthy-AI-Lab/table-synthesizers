"""Tests for scripts/model_status.py (the per-model CI status doc)."""

import importlib.util
import json
import os
import sys

import pytest

_SCRIPT = os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "model_status.py")
_spec = importlib.util.spec_from_file_location("model_status", _SCRIPT)
model_status = importlib.util.module_from_spec(_spec)
sys.modules["model_status"] = model_status  # dataclasses look the module up
_spec.loader.exec_module(model_status)


def _case(classname, name, outcome="pass"):
    body = {
        "pass": "",
        "fail": '<failure message="boom">trace</failure>',
        "error": '<error message="boom">trace</error>',
        "skip": '<skipped message="no dep"/>',
    }[outcome]
    return f'<testcase classname="{classname}" name="{name}" time="0.1">{body}</testcase>'


def _write_junit(path, cases):
    with open(path, "w") as f:
        f.write('<?xml version="1.0"?><testsuites><testsuite name="pytest">')
        f.write("".join(cases))
        f.write("</testsuite></testsuites>")


@pytest.mark.parametrize(
    "classname,name,expected",
    [
        ("tests.unit.test_patectgan", "test_fit", "PATECTGAN"),
        ("tests.unit.test_ctgan", "test_fit", "CTGAN"),
        ("tests.unit.test_dpcart", "test_fit", "DPCART"),
        ("tests.integration.test_cart_integration", "test_x", "CART"),
        ("tests.integration.test_edge_cases.TestTiny", "test_fit[TabDiff0]", "TabDiff"),
        ("tests.integration.test_edge_cases.TestTiny", "test_fit[PATECTGAN]", "PATECTGAN"),
        ("tests.integration.test_edge_cases.TestTiny", "test_fit[TVAE1]", "TVAE"),
        ("tests.integration.test_models_comprehensive", "test_m[CTGAN-adult]", "CTGAN"),
        ("tests.unit.test_base_codec", "test_order", None),
        ("tests.integration.test_edge_cases.TestTiny", "test_fit[VAE]", None),
    ],
)
def test_model_for_case(classname, name, expected):
    assert model_status.model_for_case(classname, name) == expected


def test_collect_counts_per_stage_and_model(tmp_path):
    _write_junit(tmp_path / "unit.xml", [
        _case("tests.unit.test_aim", "test_a"),
        _case("tests.unit.test_aim", "test_b", "skip"),
        _case("tests.unit.test_ctgan", "test_c", "fail"),
    ])
    _write_junit(tmp_path / "edge.xml", [
        _case("tests.integration.test_edge_cases.T", "test_x[AIM0]"),
        _case("tests.integration.test_edge_cases.T", "test_x[AIM1]", "error"),
    ])
    results = model_status.collect(str(tmp_path))
    assert results["unit"]["AIM"].passed == 1
    assert results["unit"]["AIM"].skipped == 1
    assert results["unit"]["CTGAN"].failed == 1
    assert results["edge"]["AIM"].passed == 1
    assert results["edge"]["AIM"].failed == 1
    assert "gpu" not in results


def test_render_lists_every_model_and_marks_missing_stages(tmp_path):
    _write_junit(tmp_path / "unit.xml", [
        _case("tests.unit.test_aim", "test_a"),
        _case("tests.unit.test_ctgan", "test_c", "fail"),
    ])
    (tmp_path / "unit-env.json").write_text(json.dumps(
        {"image": "ghcr.io/x/table-synthesizers-base:latest", "python": "3.11.18", "torch": "2.15.0"}))
    publish = {"conclusion": "failure", "head_sha": "abc1234def", "url": "https://example/run/1",
               "jobs": {"base": "failure", "gpu": "success", "synthcity": "skipped"}}
    (tmp_path / "publish.json").write_text(json.dumps(publish))
    text, _ = model_status.render(str(tmp_path), sha="0123456789abcdef", run_url="https://example/ci/2")

    for model in model_status.MODELS:
        assert f"| {model} |" in text, model
    aim_row = next(line for line in text.splitlines() if line.startswith("| AIM |"))
    assert "pass 1" in aim_row and "not run" in aim_row
    ctgan_row = next(line for line in text.splitlines() if line.startswith("| CTGAN |"))
    assert "FAIL 1 of 1" in ctgan_row
    assert "3.11.18" in text and "0123456" in text
    assert "tests.unit.test_ctgan::test_c" in text      # failure details
    assert "gpu: success" in text and "base: failure" in text


def test_models_excluded_from_ci_say_so(tmp_path):
    _write_junit(tmp_path / "unit.xml", [_case("tests.unit.test_aim", "test_a")])
    text, _ = model_status.render(str(tmp_path), sha="0" * 40, run_url="https://example/ci/2")
    smote_row = next(line for line in text.splitlines() if line.startswith("| SMOTE |"))
    assert "excluded from CI" in smote_row
    assert "not run" in smote_row      # stages that did not run stay "not run"


def _row(text, model):
    return next(line for line in text.splitlines() if line.startswith(f"| {model} |"))


def test_models_scope_updates_only_tested_rows(tmp_path):
    first = tmp_path / "run1"
    first.mkdir()
    _write_junit(first / "unit.xml", [
        _case("tests.unit.test_aim", "test_a"),
        _case("tests.unit.test_ctgan", "test_c", "fail"),
    ])
    _, state = model_status.render(str(first), sha="a" * 40, run_url="https://example/ci/1",
                                   scope="full", date="2026-12-01")

    second = tmp_path / "run2"
    second.mkdir()
    _write_junit(second / "unit.xml", [_case("tests.unit.test_ctgan", "test_c")])
    text, state2 = model_status.render(str(second), sha="b" * 40, run_url="https://example/ci/2",
                                       scope="models", selected=["CTGAN"], previous=state,
                                       date="2026-12-05")

    ctgan = _row(text, "CTGAN")
    assert "pass 1" in ctgan and "bbbbbbb" in ctgan and "2026-12-05" in ctgan
    aim = _row(text, "AIM")                      # not tested in run 2: kept from run 1
    assert "pass 1" in aim and "aaaaaaa" in aim and "2026-12-01" in aim
    assert "tests.unit.test_ctgan::test_c" not in text   # the old failure is gone
    assert state2["models"]["AIM"]["sha"] == "a" * 40


def test_model_never_tested_says_so(tmp_path):
    _write_junit(tmp_path / "unit.xml", [_case("tests.unit.test_aim", "test_a")])
    text, _ = model_status.render(str(tmp_path), sha="c" * 40, run_url="https://example/ci/3",
                                  scope="models", selected=["AIM"], previous=None, date="2026-12-06")
    assert "never tested" in _row(text, "CTGAN")
