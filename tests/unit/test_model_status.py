"""Tests for scripts/model_status.py (the per-model CI status doc)."""

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

# The images do not hold scripts/, so leave this module out of a run in an image.
pytestmark = pytest.mark.repo
if not Path(__file__).resolve().parents[2].joinpath("scripts").is_dir():
    pytest.skip("needs scripts/ from the repo checkout", allow_module_level=True)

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
        "xfail": '<skipped type="pytest.xfail" message="#85: needs one-hot input"/>',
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


def test_smote_row_shows_its_ci_results(tmp_path):
    """CI runs the SMOTE tests since #54, so the row shows results, not an exclusion."""
    _write_junit(tmp_path / "unit.xml", [_case("tests.unit.test_smote", "test_smote_fit_and_sample")])
    _write_junit(tmp_path / "edge.xml", [_case("tests.integration.test_edge_cases.TestTiny", "test_fit[CTGAN]")])
    text, _ = model_status.render(str(tmp_path), sha="0" * 40, run_url="https://example/ci/2")
    smote_row = next(line for line in text.splitlines() if line.startswith("| SMOTE |"))
    assert "pass 1" in smote_row
    assert "no tests" in smote_row     # the edge stage has no SMOTE case
    assert "not run" in smote_row      # stages that did not run stay "not run"
    assert "excluded from CI" not in text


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


def _unit_cases(module, passed, skipped, failed=0):
    return ([_case(f"tests.unit.{module}", f"test_p{i}") for i in range(passed)]
            + [_case(f"tests.unit.{module}", f"test_s{i}", "skip") for i in range(skipped)]
            + [_case(f"tests.unit.{module}", f"test_f{i}", "fail") for i in range(failed)])


def test_mostly_skipped_cells_say_so(tmp_path):
    """A stage with more skipped than passed tests must not read as a plain pass."""
    _write_junit(tmp_path / "unit.xml",
                 _unit_cases("test_cllm", 1, 20)          # mostly skipped
                 + _unit_cases("test_tabpfgen", 3, 1)     # mostly ran
                 + _unit_cases("test_ctgan", 2, 2)        # equal: not "mostly"
                 + _unit_cases("test_tvae", 1, 10, failed=1))  # a failure wins
    text, _ = model_status.render(str(tmp_path), sha="0" * 40, run_url="https://example/ci/2")
    assert "mostly skipped: pass 1, 20 skipped" in _row(text, "CLLM")
    assert "| pass 3, 1 skipped |" in _row(text, "TabPFGen")
    assert "| pass 2, 2 skipped |" in _row(text, "CTGAN")
    assert "FAIL 1 of 2, 10 skipped" in _row(text, "TVAE")


def test_skipped_section_lists_mostly_and_fully_skipped_stages(tmp_path):
    _write_junit(tmp_path / "unit.xml",
                 _unit_cases("test_cllm", 1, 20) + _unit_cases("test_aim", 0, 3)
                 + _unit_cases("test_tabpfgen", 3, 1))
    text, _ = model_status.render(str(tmp_path), sha="0" * 40, run_url="https://example/ci/2")
    section = text.split("## Mostly skipped", 1)[1].split("\n## ", 1)[0]
    assert "**CLLM** (unit): mostly skipped: pass 1, 20 skipped" in section
    assert "**AIM** (unit): skipped" in section
    assert "TabPFGen" not in section


def test_skipped_section_says_none_when_nothing_is_skipped(tmp_path):
    _write_junit(tmp_path / "unit.xml", _unit_cases("test_tabpfgen", 3, 1))
    text, _ = model_status.render(str(tmp_path), sha="0" * 40, run_url="https://example/ci/2")
    section = text.split("## Mostly skipped", 1)[1].split("\n## ", 1)[0]
    assert section.strip().endswith("None.")


def test_cells_stored_before_the_label_get_it_when_rendered():
    """docs/model_status.json keeps cells as text; rows written before this rule still get the label."""
    cells = {"unit": "pass 1, 20 skipped", "gpu": "pass 32, 4 skipped", "integration": "no tests"}
    state = {"models": {"CLLM": {"cells": cells, "failures": {}, "sha": "a" * 40,
                                 "run_url": "https://example/ci/1", "date": "2026-12-14"}},
             "images": {}, "last_run": {}}
    text = model_status.render_state(state)
    assert "mostly skipped: pass 1, 20 skipped" in _row(text, "CLLM")
    assert "| pass 32, 4 skipped |" in _row(text, "CLLM")
    assert "**CLLM** (unit): mostly skipped: pass 1, 20 skipped" in text


def test_synthcity_stage_has_its_own_column(tmp_path):
    _write_junit(tmp_path / "synthcity.xml", [
        _case("tests.unit.test_great", "test_great_initialization"),
        _case("tests.integration.test_edge_cases.TestTiny", "test_fit[ARF]"),
        _case("tests.integration.test_edge_cases.TestTiny", "test_fit[GREAT]", "skip"),
    ])
    _write_junit(tmp_path / "edge.xml", [
        _case("tests.integration.test_edge_cases.TestTiny", "test_fit[CTGAN]"),
    ])
    state = model_status.update_state(str(tmp_path), "abc1234", "u")
    cells = {m: state["models"][m]["cells"] for m in ("GREAT", "ARF", "CTGAN", "SMOTE")}
    assert cells["GREAT"]["synthcity"] == "pass 1, 1 skipped"
    assert cells["ARF"]["synthcity"] == "pass 1"
    assert cells["CTGAN"]["synthcity"] == "n/a"
    # The base image has no synthcity, so its stages point to the synthcity column.
    assert cells["ARF"]["edge"] == "see synthcity image"
    assert cells["SMOTE"]["edge"] == "no tests"
    assert "Synthcity image" in model_status.render_state(state)


def test_readme_lists_every_model():
    # The "In README" column and the README model tables must stay in step.
    readme_path = os.path.join(os.path.dirname(__file__), "..", "..", "README.md")
    with open(readme_path, encoding="utf-8") as handle:
        readme = handle.read()
    missing = [m for m in model_status.MODELS if f"| **{m}** |" not in readme]
    assert missing == []
    assert model_status.OTHER_MODELS == []


def test_header_says_that_pass_does_not_check_output_quality():
    """A "pass" cell means only that the tests ran (#45, #80). The page must say so."""
    state = {"last_run": {"sha": "abc1234", "date": "2026-12-18", "scope": "full",
                          "run_url": "https://github.com/org/repo/actions/runs/1"}, "models": {}, "images": {}}
    text = model_status.render_state(state)
    assert "do not check the quality" in text
    assert "https://github.com/org/repo/issues/45" in text
    assert "https://github.com/org/repo/issues?q=is%3Aissue+is%3Aopen+label%3Abug" in text


def test_header_note_has_no_links_without_a_run_url():
    state = {"last_run": {"sha": "abc1234", "date": "2026-12-18", "scope": "full"}, "models": {}, "images": {}}
    text = model_status.render_state(state)
    assert "do not check the quality" in text and "#45" in text


def test_an_expected_failure_counts_as_a_known_bug_not_a_skip(tmp_path):
    """#45: pytest writes an xfail as <skipped type="pytest.xfail">. It is a known bug, not a skip."""
    _write_junit(tmp_path / "integration.xml", [
        _case("tests.integration.test_output_structure", "test_s[CTGAN]", "xfail"),
        _case("tests.integration.test_ctgan_integration", "test_a"),
        _case("tests.integration.test_ctgan_integration", "test_b", "skip"),
    ])
    counts = model_status.collect(str(tmp_path))["integration"]["CTGAN"]
    assert (counts.passed, counts.skipped, counts.xfailed) == (1, 1, 1)


def test_a_known_bug_shows_in_the_cell(tmp_path):
    _write_junit(tmp_path / "integration.xml", [
        _case("tests.integration.test_output_structure", "test_s[CTGAN]", "xfail"),
        _case("tests.integration.test_ctgan_integration", "test_a"),
    ])
    text, _ = model_status.render(str(tmp_path), sha="0123456789abcdef", run_url="https://example/ci/2")
    assert "| pass 1, 1 known bug |" in _row(text, "CTGAN")


def test_synthcity_models_skipped_in_a_base_stage_point_to_the_synthcity_column(tmp_path):
    """The base image has no synthcity, so these skips are expected, not gaps (#44)."""
    _write_junit(tmp_path / "integration.xml", [
        _case("tests.integration.test_arf_integration", "test_ARF_initialization", "skip"),
        _case("tests.integration.test_arf_integration", "test_ARF_availability", "skip"),
        _case("tests.integration.test_nflow_integration", "test_NFlow_initialization", "fail"),
        _case("tests.integration.test_cart_integration", "test_CART_x", "skip"),
    ])
    state = model_status.update_state(str(tmp_path), "abc1234", "u")
    cells = {m: state["models"][m]["cells"]["integration"] for m in ("ARF", "NFlow", "CART")}
    assert cells["ARF"] == "see synthcity image"
    assert cells["NFlow"] == "FAIL 1 of 1"  # a failure stays visible
    assert cells["CART"] == "skipped"  # a base model is not changed
    section = model_status.render_state(state).split("## Mostly skipped", 1)[1].split("\n## ", 1)[0]
    assert "**ARF**" not in section
    assert "**CART** (integration): skipped" in section


def _quality_case(model, table, sdmetrics=0.9, real=0.95, outcome="", **scores):
    from xml.sax.saxutils import quoteattr
    keep = {"r2": 0.8} if table == "insurance" else {"roc_auc_macro": 0.78, "f1_macro": 0.69}
    result = {"model": model, "table": table, "fidelity": {"sdmetrics_quality_score": sdmetrics},
              "fidelity_of_the_training_rows": {"sdmetrics_quality_score": real},
              "utility": {"trtr": keep, "baseline": dict.fromkeys(keep, 0.123), "tstr": scores or {"reason": "the target has one class only"}}}
    return (f'<testcase classname="tests.integration.test_quality_metrics" name="test_record_the_quality[{model}-{table}]">'
            f'<properties><property name="quality" value={quoteattr(json.dumps(result))}/></properties>{outcome}</testcase>')


def _quality(text, model):
    """The row of a model in the quality table, as {column: cell}."""
    rows = [[c.strip() for c in line.strip("|").split("|")]
            for line in text.split("## Quality", 1)[1].split("\n## ", 1)[0].splitlines() if line.startswith("|")]
    return next(dict(zip(rows[0], row)) for row in rows if row[0] == model)


def test_the_quality_numbers_of_each_model_are_in_the_page(tmp_path):
    _write_junit(tmp_path / "gpu.xml", [
        _quality_case("CART", "credit", 0.942, 0.951, roc_auc_macro=0.7094, f1_macro=0.648),
        _quality_case("CART", "insurance", 0.931, 0.933, r2=0.779)])
    _write_junit(tmp_path / "synthcity.xml", [
        _quality_case("ARF", "credit", 0.924, 0.951, roc_auc_macro=0.731, f1_macro=0.647)])
    text, _ = model_status.render(str(tmp_path), sha="0123456789abcdef", run_url="https://example/ci/2", date="2026-12-30")
    row = _quality(text, "CART")
    assert (row["credit-g: AUC-ROC"], row["credit-g: F1 (macro)"], row["credit-g: Similarity"]) == ("0.709", "0.648", "0.942")
    assert (row["insurance: R²"], row["insurance: Similarity"]) == ("0.779", "0.931")
    assert "0123456" in row["Measured"] and "2026-12-30" in row["Measured"]
    assert _quality(text, "ARF")["credit-g: AUC-ROC"] == "0.731" and _quality(text, "ARF")["insurance: R²"] == "–"
    real = _quality(text, "*Real training rows*")
    assert (real["credit-g: AUC-ROC"], real["credit-g: Similarity"], real["insurance: R²"]) == ("0.780", "0.951", "0.800")
    assert _quality(text, "GREAT")["Measured"] == "not measured"
    assert "not equal to the score of the SDMetrics report" in text


def test_a_run_of_one_model_keeps_the_quality_numbers_of_the_others(tmp_path):
    first, second = tmp_path / "1", tmp_path / "2"
    first.mkdir()
    second.mkdir()
    _write_junit(first / "gpu.xml", [_quality_case(m, "credit", roc_auc_macro=0.6, f1_macro=0.5) for m in ("CART", "TVAE")])
    _, state = model_status.render(str(first), sha="a" * 40, run_url="https://example/ci/1")
    state = json.loads(json.dumps(state))
    _write_junit(second / "gpu.xml", [_quality_case("TVAE", "credit", roc_auc_macro=0.7, f1_macro=0.5),
                                      _quality_case("CART", "credit", roc_auc_macro=0.1, f1_macro=0.1)])
    text, _ = model_status.render(str(second), sha="b" * 40, run_url="https://example/ci/2", scope="models",
                                  selected=["TVAE"], previous=state)
    assert _quality(text, "TVAE")["credit-g: AUC-ROC"] == "0.700" and "bbbbbbb" in _quality(text, "TVAE")["Measured"]
    assert _quality(text, "CART")["credit-g: AUC-ROC"] == "0.600" and "aaaaaaa" in _quality(text, "CART")["Measured"]


def test_several_seeds_give_the_mean_and_the_range(tmp_path):
    _write_junit(tmp_path / "gpu.xml", [_quality_case("CART", "insurance", r2=r2) for r2 in (-0.353, 0.1, 0.487)])
    text, state = model_status.render(str(tmp_path), sha="a" * 40, run_url="https://example/ci/1")
    row = _quality(text, "CART")
    assert row["insurance: R²"] == "0.078 (-0.353 to 0.487)" and row["insurance: Similarity"] == "0.900"
    assert row["Seeds"] == "3"
    assert _quality(text, "*Real training rows*")["insurance: R²"] == "0.800"
    assert model_status.render_state(json.loads(json.dumps(state))) == text


def test_the_baseline_has_a_row_on_the_page(tmp_path):
    _write_junit(tmp_path / "gpu.xml", [_quality_case("CART", "insurance", r2=0.7)])
    text, _ = model_status.render(str(tmp_path), sha="a" * 40, run_url="https://example/ci/1")
    row = _quality(text, "*Baseline*")
    assert row["insurance: R²"] == "0.123" and row["insurance: Similarity"] == "–"


def test_the_numbers_of_an_earlier_version_stay_on_the_page(tmp_path):
    """Its state file has one number, not a list. A run of some models keeps the other rows."""
    old = {"quality": {"TVAE": {"tables": {"insurance": {"r2": 0.744}}, "sha": "b" * 40, "run_url": "u", "date": "d"}}}
    _write_junit(tmp_path / "gpu.xml", [_quality_case("CART", "insurance", r2=0.7)])
    text, _ = model_status.render(str(tmp_path), sha="a" * 40, run_url="https://example/ci/1", scope="models",
                                  selected=["CART"], previous=old)
    assert _quality(text, "TVAE")["insurance: R²"] == "0.744" and _quality(text, "TVAE")["Seeds"] == "1"


def test_missing_quality_numbers_do_not_stop_the_page(tmp_path):
    _write_junit(tmp_path / "gpu.xml", [_quality_case("CART", "credit", None)])   # no score, and one class only
    text, state = model_status.render(str(tmp_path), sha="a" * 40, run_url="https://example/ci/1")
    assert _quality(text, "CART")["credit-g: AUC-ROC"] == _quality(text, "CART")["credit-g: Similarity"] == "–"
    del state["quality"]   # the state file from before this table
    assert "No quality numbers" in model_status.render_state(state)
