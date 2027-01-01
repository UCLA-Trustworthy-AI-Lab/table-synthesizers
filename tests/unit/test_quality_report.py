"""Tests for scripts/quality_report.py (the quality numbers in the summary of a CI run)."""

import importlib.util
import json
from pathlib import Path
from xml.sax.saxutils import quoteattr

import pytest

# The images do not hold scripts/, so leave this module out of a run in an image.
pytestmark = pytest.mark.repo
_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "quality_report.py"
if not _SCRIPT.parent.is_dir():
    pytest.skip("needs scripts/ from the repo checkout", allow_module_level=True)
_spec = importlib.util.spec_from_file_location("quality_report", _SCRIPT)
quality_report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(quality_report)


def _result(model="CTGAN", table="insurance", task="regression", **scores):
    real = {"r2": 0.81, "rmse": 0.44, "mae": 0.22} if task == "regression" else \
        {"roc_auc_macro": 0.78, "f1_macro": 0.66, "accuracy": 0.75}
    fidelity = {"column_distance_mean": 0.12, "correlation_difference_mean": 0.05, "sdmetrics_quality_score": 0.8}
    return {"model": model, "table": table, "fidelity": fidelity,
            "fidelity_of_the_training_rows": {**fidelity, "column_distance_mean": 0.031},
            "utility": {"task": task, "target": "charges", "trtr": real, "tstr": {**real, **scores}},
            "privacy": {"exact_copy_rate": 0.25, "exact_copy_rate_holdout": 0.0, "closer_to_train_share": 0.55},
            "outside_range": {"columns": {"charges": 2}, "rows_share": 0.002, "furthest": 0.31,
                              "rows_share_holdout": 0.005, "furthest_holdout": 0.02},
            "rare_labels": {"rare_labels": 3, "kept_share": 0.46, "kept_share_holdout": 0.97,
                            "labels_with_enough_rows": 9, "lost_labels": 2}}


def _report(path, cases):
    body = ""
    for model, table, result, outcome in cases:
        prop = f'<properties><property name="quality" value={quoteattr(json.dumps(result))}/></properties>' if result else ""
        body += f'<testcase classname="tests.integration.test_quality_metrics" name="test_q[{model}-{table}]">{prop}{outcome}</testcase>'
    path.write_text(f'<?xml version="1.0"?><testsuites><testsuite name="pytest">{body}</testsuite></testsuites>')
    return str(path)


def _row(text, name):
    (line,) = [x for x in text.splitlines() if x.startswith(f"| {name} |")]
    return [cell.strip() for cell in line.strip("|").split("|")]


def test_each_model_has_a_row_with_r2_and_the_other_numbers(tmp_path):
    text = quality_report.render([_report(tmp_path / "gpu.xml", [("CTGAN", "insurance", _result(r2=-0.2), "")])])
    header = _row(text, "Model")
    row = dict(zip(header, _row(text, "CTGAN")))
    assert row["R²"] == "-0.200" and row["RMSE"] == "0.440" and row["MAE"] == "0.220"
    assert row["Column distance"] == "0.120" and row["Correlation difference"] == "0.050"
    assert row["Similarity score"] == "0.800"
    assert row["Exact copies"] == "25.0%" and row["Nearer to training"] == "0.550"
    assert row["Rare labels kept"] == "0.460" and row["Lost labels"] == "2 of 9"
    assert row["Rows outside the range"] == "0.2%" and row["Furthest outside"] == "0.310"
    real = dict(zip(header, _row(text, "*Real training rows*")))
    assert real["R²"] == "0.810" and real["Column distance"] == "0.031" and real["Rare labels kept"] == "0.970"
    assert real["Rows outside the range"] == "0.5%" and real["Furthest outside"] == "0.020"


def test_a_class_target_has_auc_and_f1(tmp_path):
    result = _result(table="credit-g", task="classification", roc_auc_macro=None)
    text = quality_report.render([_report(tmp_path / "gpu.xml", [("CTGAN", "credit", result, "")])])
    row = dict(zip(_row(text, "Model"), _row(text, "CTGAN")))
    assert row["AUC-ROC"] == "–" and row["F1 (macro)"] == "0.660" and row["Accuracy"] == "0.750"
    assert "R²" not in row


def test_a_model_without_numbers_is_named(tmp_path):
    text = quality_report.render([_report(tmp_path / "gpu.xml", [
        ("CTGAN", "insurance", _result(), ""),
        ("ARF", "insurance", None, '<skipped message="ARF is not installed&#10;Install it with: x"/>'),
        ("ARF", "credit", None, '<skipped message="ARF is not installed"/>'),
        ("TVAE", "insurance", None, '<failure message="boom">trace</failure>')])])
    assert text.count("ARF: skipped (ARF is not installed)") == 1   # one line for all its tests
    assert "TVAE (insurance): failed" in text


def test_a_utility_with_only_a_reason_does_not_stop_the_report(tmp_path):
    result = _result()
    result["utility"]["tstr"] = {"reason": "no complete row"}
    result["privacy"] = {"reason": "fewer than 2 complete rows in a table"}
    text = quality_report.render([_report(tmp_path / "gpu.xml", [("CTGAN", "insurance", result, "")])])
    row = dict(zip(_row(text, "Model"), _row(text, "CTGAN")))
    assert row["R²"] == row["Exact copies"] == "–"


def test_a_run_without_the_quality_test_says_so(tmp_path):
    assert "No quality numbers" in quality_report.render([_report(tmp_path / "gpu.xml", [])])
    assert "No quality numbers" in quality_report.render([str(tmp_path / "absent.xml")])


def test_several_seeds_give_the_mean_and_the_range(tmp_path):
    cases = []
    for seed, r2, lost in ((0, 0.2, 2), (1, 0.4, 0), (2, 0.9, 1)):
        result = {**_result(r2=r2), "seed": seed, "cpu": "CPU A" if seed < 2 else "CPU B"}
        result["rare_labels"]["lost_labels"] = lost
        cases.append(("CTGAN", f"insurance-{seed}", result, ""))
    text = quality_report.render([_report(tmp_path / "gpu.xml", cases)])
    row = dict(zip(_row(text, "Model"), _row(text, "CTGAN")))   # one row for the three seeds
    assert row["R²"] == "0.500 (0.200 to 0.900)" and row["Seeds"] == "3"
    assert row["RMSE"] == "0.440"   # no range, because the seeds give the same number
    assert row["Lost labels"] == "1.0 (0 to 2) of 9"
    assert dict(zip(_row(text, "Model"), _row(text, "*Real training rows*")))["R²"] == "0.810"
    assert "CPU A: seeds 0, 1" in text and "CPU B: seed 2" in text


def test_a_seed_without_a_number_is_visible(tmp_path):
    """A mean of the good seeds only would hide the problem."""
    good, bad = {**_result(r2=0.5), "seed": 0}, {**_result(), "seed": 1}
    bad["utility"]["tstr"] = {"reason": "no complete row"}
    text = quality_report.render([_report(tmp_path / "gpu.xml", [
        ("CTGAN", "insurance-0", good, ""), ("CTGAN", "insurance-1", bad, ""),
        ("CTGAN", "insurance-2", None, '<failure message="boom">trace</failure>')])])
    row = dict(zip(_row(text, "Model"), _row(text, "CTGAN")))
    assert row["R²"] == "0.500 [1 of 2 seeds]" and row["Seeds"] == "2"
    assert "CTGAN (insurance-2): failed" in text


def test_the_baseline_has_a_row(tmp_path):
    result = _result()
    result["utility"]["baseline"] = {"r2": -0.009, "rmse": 1.032, "mae": 0.758}
    text = quality_report.render([_report(tmp_path / "gpu.xml", [("CTGAN", "insurance-0", result, "")])])
    row = dict(zip(_row(text, "Model"), _row(text, "*Baseline*")))
    assert (row["R²"], row["RMSE"], row["Similarity score"], row["Exact copies"]) == ("-0.009", "1.032", "–", "–")
