#!/usr/bin/env python3
"""Print the quality numbers of a CI run as Markdown (#45).

tests/integration/test_quality_metrics.py puts the result of stg.evaluate into the JUnit report,
as the property "quality" of its test case. CI adds this text to the summary of the run.
The numbers have no limit: the lab decides the limits.

Usage: python scripts/quality_report.py REPORT.xml [REPORT.xml ...]
"""

import json
import os
import re
import sys
import xml.etree.ElementTree as ET

MODULE = "test_quality_metrics"
SCORES = {"regression": [("R²", "r2"), ("RMSE", "rmse"), ("MAE", "mae")],
          "classification": [("AUC-ROC", "roc_auc_macro"), ("F1 (macro)", "f1_macro"), ("Accuracy", "accuracy")]}
FIDELITY = [("Column distance", "column_distance_mean"), ("Correlation difference", "correlation_difference_mean"),
            ("Similarity score", "sdmetrics_quality_score")]
INTRO = """## Quality of the synthetic tables

Each model trained one time with the short settings of the CI tests. **These numbers do not make the run fail.** \
Use them to find a defect, not to rank the models. GREAT (too slow) and CLLM (needs an LLM server) are not measured.

- **Column distance** and **correlation difference**: 0 is best. **Similarity score**: 1 is best. \
It has the parts of the SDMetrics quality score, but it uses the same groups of numbers for both tables, \
so it is not equal to the score of the SDMetrics report.
- **R², AUC-ROC, macro F1 (each class has the same weight), accuracy** (1 is best), **RMSE and MAE** (0 is best): a random forest learns the target from the \
synthetic rows and predicts real rows that the model did not see.
- **Exact copies** of training rows: a high value shows that the model repeats real rows. \
**Nearer to training**: about 0.5 is expected.
- **Rare labels kept** (labels of 0.5% to 5%): 1 is best, 0 is the worst. Other real rows are also below 1. **Lost labels**: labels with 20 or more training rows that are not in the samples.
- **Rows outside the range**: rows with a number below the minimum or above the maximum of the training rows. \
**Furthest outside**: the largest distance to that range, where 1 is the full range. A high value can show an impossible number, but a low value does not exclude one.
"""


def _number(value, form=".3f"):
    return "–" if value is None else format(value, form)


def _cells(result, real=False):
    """The numbers of one model, or of the real training rows."""
    fidelity = result["fidelity_of_the_training_rows" if real else "fidelity"]
    utility, privacy, rare = result["utility"] or {}, result["privacy"], result["rare_labels"]
    outside, end = result["outside_range"], "_holdout" if real else ""
    scores = utility.get("trtr" if real else "tstr") or {}
    return ([_number(fidelity.get(key)) for _, key in FIDELITY]
            + [_number(scores.get(key)) for _, key in SCORES[utility["task"]]]
            + (["–", "–"] if real else [_number(privacy.get("exact_copy_rate"), ".1%"),
                                        _number(privacy.get("closer_to_train_share"))])
            + [_number(rare["kept_share_holdout" if real else "kept_share"]),
               "–" if real else f"{rare['lost_labels']} of {rare['labels_with_enough_rows']}",
               _number(outside["rows_share" + end], ".1%"), _number(outside["furthest" + end])])


def read(paths):
    """(results, notes): the numbers, and one line for each test without numbers."""
    results, notes = [], set()
    for path in filter(os.path.isfile, paths):
        for case in ET.parse(path).getroot().iter("testcase"):
            if MODULE not in case.get("classname", ""):
                continue
            for item in case.iter("property"):
                if item.get("name") == "quality":
                    results.append(json.loads(item.get("value")))
                    break
            else:
                skipped = case.find("skipped")
                state = f"skipped ({(skipped.get('message') or 'no reason').splitlines()[0]})" if skipped is not None else "failed"
                name = re.search(r"\[(\w+)", case.get("name", ""))
                notes.add(f"- {name.group(1) if name else case.get('name')}: {state}")
    return results, sorted(notes)


def render(paths):
    results, notes = read(paths)
    if not results:
        return "\n".join(["No quality numbers in this run.", *notes]) + "\n"
    lines = [INTRO]
    for table in dict.fromkeys(r["table"] for r in results):
        rows = [r for r in results if r["table"] == table]
        utility = rows[0]["utility"]
        header = (["Model"] + [title for title, _ in FIDELITY] + [title for title, _ in SCORES[utility["task"]]]
                  + ["Exact copies", "Nearer to training", "Rare labels kept", "Lost labels",
                     "Rows outside the range", "Furthest outside"])
        lines += [f"### {table} (target: {utility['target']})", "", "| " + " | ".join(header) + " |",
                  "|" + "---|" * len(header),
                  "| " + " | ".join(["*Real training rows*"] + _cells(rows[0], real=True)) + " |"]
        lines += ["| " + " | ".join([r["model"]] + _cells(r)) + " |" for r in rows] + [""]
    if notes:
        lines += ["### Not measured", "", *notes, ""]
    return "\n".join(lines)


if __name__ == "__main__":
    print(render(sys.argv[1:]))
