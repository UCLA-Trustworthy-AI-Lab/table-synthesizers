#!/usr/bin/env python3
"""Write docs/MODEL_STATUS.md: CI test status and quality numbers for each model.

CI calls this on main after the test stages finish. Input is
a directory of pytest JUnit XML reports and small JSON files:

  <stage>.xml        pytest --junitxml output; stage is unit, integration,
                     edge or gpu
  <stage>-env.json   {"image": ..., "python": ..., "torch": ...} for the
                     image that ran the stage
  publish.json       the latest "Publish Images to GHCR" run on main:
                     {"conclusion", "head_sha", "url", "jobs": {tier: result}}

The doc is rendered from docs/model_status.json. A run with --scope models
replaces only the rows of the models it tested; other rows keep their last
result.

Usage:
  python scripts/model_status.py REPORTS_DIR --sha SHA --run-url URL \
      [--scope full|models --models A,B] [--state docs/model_status.json] \
      [--out docs/MODEL_STATUS.md]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.join(_HERE, "..", "tests")]
import model_map  # noqa: E402  (tests/model_map.py: one map for CI selection and this doc)
import quality_report  # noqa: E402  (reads the numbers of tests/integration/test_quality_metrics.py)

# Models in README.md order, then registered models the README does not list.
README_MODELS = [
    "Identity", "TVAE", "SMOTE", "CART", "DPCART", "AIM",
    "TabDDPM", "AutoDiff", "CTGAN", "PATECTGAN", "TabSyn", "LTM_VAE", "TabDiff",
    "GaussianCopula", "TabPFGen", "TabPFNUnsupervised", "CLLM",
    "ARF", "NFlow", "BayesianNetwork", "GREAT",
]
OTHER_MODELS: list = []
MODELS = README_MODELS + OTHER_MODELS

# Images that contain each model (from the docker/Dockerfile.* headers).
IMAGES = {
    "Identity": "base", "SMOTE": "base", "CART": "base", "DPCART": "base",
    "AIM": "base, gpu", "GaussianCopula": "base, gpu",
    "TVAE": "base, gpu", "CTGAN": "base, gpu", "PATECTGAN": "base, gpu",
    "TabDiff": "base, gpu", "TabPFGen": "base, gpu",
    "TabDDPM": "gpu", "AutoDiff": "gpu", "TabSyn": "gpu", "LTM_VAE": "gpu",
    "TabPFNUnsupervised": "gpu", "CLLM": "gpu",
    "ARF": "synthcity", "NFlow": "synthcity",
    "BayesianNetwork": "synthcity", "GREAT": "synthcity",
}

# These models need the synthcity image. Only the "Synthcity Tests" job runs it.
SYNTHCITY_MODELS = {m for m, tiers in IMAGES.items() if tiers == "synthcity"}

STAGES = [
    ("unit", "Unit"),
    ("integration", "Integration"),
    ("edge", "Edge cases"),
    ("gpu", "GPU image (CPU)"),
    ("synthcity", "Synthcity image"),
]
TIERS = ["base", "gpu", "synthcity"]

# Columns of the quality table: (title, table of the test, key). "similarity" is not a utility score.
QUALITY = [
    ("credit-g: AUC-ROC", "credit", "roc_auc_macro"), ("credit-g: F1 (macro)", "credit", "f1_macro"),
    ("credit-g: Similarity", "credit", "similarity"),
    ("insurance: R²", "insurance", "r2"), ("insurance: Similarity", "insurance", "similarity"),
]
REAL_ROWS, BASELINE = "*Real training rows*", "*Baseline*"
REFERENCES = (REAL_ROWS, BASELINE)   # rows that are not a model

assert set(MODELS) == set(model_map.MODELS), "keep MODELS in step with tests/model_map.py"


@dataclass
class Counts:
    passed: int = 0
    failed: int = 0
    skipped: int = 0
    xfailed: int = 0  # expected failures: known bugs with an issue (#45)
    failures: List[str] = field(default_factory=list)


def model_for_case(classname: str, name: str) -> Optional[str]:
    """Model that a JUnit test case tests, or None (same rules as pytest --models)."""
    parts = classname.split(".")
    mods = [i for i, part in enumerate(parts) if part.startswith("test_")]
    if not mods:
        return None
    m = mods[-1]
    nodeid = "/".join(parts[: m + 1]) + ".py::" + "::".join(parts[m + 1:] + [name])
    model = model_map.model_for_nodeid(nodeid)
    return model if model in MODELS else None


def collect(reports_dir: str) -> Dict[str, Dict[str, Counts]]:
    """Count passed, failed and skipped tests for each stage and model."""
    results: Dict[str, Dict[str, Counts]] = {}
    for stage, _ in STAGES:
        path = os.path.join(reports_dir, f"{stage}.xml")
        if not os.path.isfile(path):
            continue
        per_model: Dict[str, Counts] = defaultdict(Counts)
        for case in ET.parse(path).getroot().iter("testcase"):
            classname, name = case.get("classname", ""), case.get("name", "")
            model = model_for_case(classname, name)
            if model is None:
                continue
            counts = per_model[model]
            if case.find("failure") is not None or case.find("error") is not None:
                counts.failed += 1
                counts.failures.append(f"{classname}::{name}")
            elif case.find("skipped") is not None:
                if case.find("skipped").get("type") == "pytest.xfail":
                    counts.xfailed += 1
                else:
                    counts.skipped += 1
            else:
                counts.passed += 1
        results[stage] = per_model
    return results


MOSTLY_SKIPPED = "mostly skipped"


_PASS_SKIP = re.compile(r"^pass (\d+), (\d+) skipped$")


def _label(cell: str) -> str:
    """Add the "mostly skipped" label to a cell stored before the label existed."""
    m = _PASS_SKIP.match(cell)
    if m and int(m.group(2)) > int(m.group(1)):
        return f"{MOSTLY_SKIPPED}: {cell}"
    return cell


def _skipped_cell(cell: str) -> bool:
    """True for a cell whose tests were all skipped or mostly skipped."""
    return cell == "skipped" or cell.startswith(MOSTLY_SKIPPED)


def _cell(stage_results: Optional[Dict[str, Counts]], model: str, stage: str = "") -> str:
    if stage == "synthcity" and model not in SYNTHCITY_MODELS:
        return "n/a"
    if stage_results is None:
        return "not run"
    counts = stage_results.get(model)
    if counts is None:
        if model in SYNTHCITY_MODELS:
            return "see synthcity image"
        return "no tests"
    ran = counts.passed + counts.failed
    if not ran and not counts.xfailed and model in SYNTHCITY_MODELS and stage != "synthcity":
        # The tests skip on purpose here: only the synthcity image has the model.
        return "see synthcity image"
    if counts.failed:
        text = f"FAIL {counts.failed} of {ran}"
    elif ran:
        text = f"pass {counts.passed}"
    else:
        text = "skipped"
    if counts.skipped and ran:
        text += f", {counts.skipped} skipped"
    if counts.xfailed:
        bugs = f"{counts.xfailed} known bug" + ("s" if counts.xfailed > 1 else "")
        text = bugs if text == "skipped" and not counts.skipped else f"{text}, {bugs}"
    if not counts.failed and counts.skipped > counts.passed and ran:
        # More skipped than run: do not let it read as a plain pass.
        text = f"{MOSTLY_SKIPPED}: {text}"
    return text


def _load_json(path: str) -> Optional[dict]:
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f)


def _record(results, model, sha, run_url, date):
    cells = {stage: _cell(results.get(stage), model, stage) for stage, _ in STAGES}
    failures = {stage: results[stage][model].failures
                for stage, _ in STAGES
                if stage in results and model in results[stage] and results[stage][model].failed}
    return {"cells": cells, "failures": failures, "sha": sha, "run_url": run_url, "date": date}


def _quality_numbers(result, source="tstr"):
    scores = (result.get("utility") or {}).get(source) or {}
    fidelity = {"tstr": result["fidelity"], "trtr": result["fidelity_of_the_training_rows"], "baseline": {}}[source]
    numbers = {**scores, "similarity": fidelity.get("sdmetrics_quality_score")}
    return {key: numbers.get(key) for _, table, key in QUALITY if table == result["table"]}


def collect_quality(reports_dir):
    """{model: {table: {key: [number of each seed]}}} of the quality test, with one more row for each reference."""
    results, _ = quality_report.read(os.path.join(reports_dir, f"{stage}.xml") for stage, _ in STAGES)
    out: Dict[str, dict] = defaultdict(dict)
    for result in results:
        for key, number in _quality_numbers(result).items():
            out[result["model"]].setdefault(result["table"], {}).setdefault(key, []).append(number)
        for name, source in ((REAL_ROWS, "trtr"), (BASELINE, "baseline")):   # the same for each seed
            out[name][result["table"]] = {key: [n] for key, n in _quality_numbers(result, source).items()}
    return out


def update_state(reports_dir, sha, run_url, scope="full", selected=None, previous=None, date=""):
    """New state: rows of the tested models from this run, other rows from `previous`."""
    results = collect(reports_dir)
    tested = set(MODELS) if scope == "full" else set(selected or []) & set(MODELS)
    old = previous or {}
    state = {"models": dict(old.get("models", {})), "images": dict(old.get("images", {})),
             "publish": old.get("publish"), "quality": dict(old.get("quality", {}))}
    for name, tables in collect_quality(reports_dir).items():
        if name in tested or name in REFERENCES:
            before = state["quality"].get(name, {}).get("tables", {}) if name in REFERENCES else {}
            state["quality"][name] = {"tables": {**before, **tables}, "sha": sha, "run_url": run_url, "date": date}
    for model in MODELS:
        if model in tested:
            state["models"][model] = _record(results, model, sha, run_url, date)
    for stage, _ in STAGES:
        env = _load_json(os.path.join(reports_dir, f"{stage}-env.json"))
        if env:
            state["images"][stage] = dict(env, sha=sha, date=date)
    publish = _load_json(os.path.join(reports_dir, "publish.json"))
    if publish:
        state["publish"] = publish
    state["last_run"] = {"sha": sha, "run_url": run_url, "date": date, "scope": scope,
                         "models": sorted(tested)}
    return state


def _quality_note(run_url):
    """A pass shows only that the tests ran. Link the quality issue and the open bugs."""
    base = run_url.split("/actions/", 1)[0] if "/actions/" in run_url else ""
    if base:
        quality = f"[#45]({base}/issues/45)"
        bugs = f"[open issues with the label bug]({base}/issues?q=is%3Aissue+is%3Aopen+label%3Abug)"
    else:
        quality, bugs = "#45", "the open issues with the label bug"
    return ("A `pass` cell shows that the tests of the model ran with no failure. Most tests "
            f"check only that `fit` and `sample` run. They do not check the quality of the "
            f"synthetic data ({quality}). The section \"Quality\" has some numbers for it. Before you use a model, read the {bugs}.")


def _quality_section(state):
    lines = ["", "## Quality", ""]
    rows = state.get("quality") or {}
    if not rows:
        return lines + ["No quality numbers yet."]
    lines += [
        "**Do not rank the models with this table.** CI trains each model with short settings. "
        "Use the table to find a defect.",
        "",
        "- A cell shows the mean of all seeds and, in parentheses, the lowest and the highest value. Each seed is one more "
        "training with other random numbers. **If the ranges of two models overlap, the table does not show which one is better.** "
        "With one seed there is no range, and chance can change a number by 0.5 or more.",
        "- **Baseline**: a model that ignores the features. It always predicts the mean or the most frequent class. "
        "A model with similar numbers does not keep the relations that predict the target.",
        "- **AUC-ROC, F1 and R²**: a random forest learns from the synthetic rows and predicts real rows that the model "
        "did not see. 1 is best. An AUC-ROC of 0.5 is a random guess. The macro F1 gives each class the same weight. An R² of 0 is no better than the mean.",
        "- **Similarity**: how similar the columns and their relations are to real rows. 1 is best. It has the parts of "
        "the SDMetrics quality score, but it uses the same groups of numbers for both tables, so it is not equal to "
        "the score of the SDMetrics report. A high score does not show "
        "that the table is useful, and a model that copies real rows also gets a high score.",
        "- The summary of each CI run has more numbers, for example exact copies and lost rare labels.",
        "",
        "| Model | " + " | ".join(title for title, _, _ in QUALITY) + " | Seeds | Measured |",
        "|" + "---|" * (len(QUALITY) + 3),
    ]
    for name in [*REFERENCES, *MODELS]:
        rec = rows.get(name) or {}
        numbers = [rec.get("tables", {}).get(table, {}).get(key) for _, table, key in QUALITY]
        numbers = [n if isinstance(n, list) else [n] for n in numbers]   # an earlier version wrote one number
        cells = [quality_report.summarize(n) for n in numbers]
        cells.append("–" if name in REFERENCES or not rec else str(max(map(len, numbers))))
        measured = f"[`{rec['sha'][:7]}`]({rec['run_url']}) {rec['date']}" if rec else "not measured"
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {measured} |")
    return lines


def render_state(state):
    last = state.get("last_run", {})
    run_url = last.get("run_url", "")
    publish = state.get("publish")
    publish_jobs = (publish or {}).get("jobs", {})
    if last.get("scope") == "full":
        tested_text = "all models"
    else:
        tested_text = ", ".join(last.get("models", [])) or "no models"
    lines = [
        "# Model status",
        "",
        "<!-- Generated by scripts/model_status.py in CI from docs/model_status.json. Do not edit by hand. -->",
        "",
        "CI tests only the models that a change touches. A change to shared code, and a "
        "weekly scheduled run, test every model. Each row shows the latest CI run that "
        "tested that model (the \"Last tested\" column).",
        "",
        f"Latest run: commit `{str(last.get('sha', ''))[:7]}` on {last.get('date', '?')}, "
        f"tested {tested_text} ([run {run_url.rsplit('/', 1)[-1]}]({run_url})).",
        "",
        "Each test cell shows the tests for that model in one CI stage: "
        "`pass N`, `FAIL F of N`, `skipped` (all tests skipped, usually because "
        "an optional dependency is missing), `mostly skipped` (no failures, but more "
        "tests skipped than passed), `N known bug(s)` (expected failures: tests marked "
        "xfail that name an open issue), `no tests`, `see synthcity image` (the model has its "
        "results in the Synthcity image column), `n/a` (the model does not use this image), "
        "or `not run` (the stage did not run). "
        "LTM_VAE has no code on main.",
        "",
        _quality_note(run_url),
        "",
        "## Models",
        "",
        "| Model | In README | Images | " + " | ".join(title for _, title in STAGES)
        + " | GHCR | Last tested |",
        "|---|---|---|" + "---|" * len(STAGES) + "---|---|",
    ]
    for model in MODELS:
        tiers = [t.strip() for t in IMAGES.get(model, "").split(",") if t.strip()]
        ghcr = ", ".join(f"{t}: {publish_jobs.get(t, 'unknown')}" for t in tiers) or "unknown"
        readme = "yes" if model in README_MODELS else "no"
        rec = state["models"].get(model)
        if rec:
            cells = [_label(rec["cells"].get(stage, "not run")) for stage, _ in STAGES]
            last_tested = f"[`{rec['sha'][:7]}`]({rec['run_url']}) {rec['date']}"
        else:
            cells = ["never tested"] * len(STAGES)
            last_tested = "never"
        lines.append(f"| {model} | {readme} | {', '.join(tiers)} | " + " | ".join(cells)
                     + f" | {ghcr} | {last_tested} |")

    lines += _quality_section(state)

    lines += ["", "## Images", "", "| CI stage | Image | Python | torch | As of |",
              "|---|---|---|---|---|"]
    for stage, title in STAGES:
        env = state["images"].get(stage)
        if env:
            lines.append(f"| {title} | `{env.get('image', '?')}` | {env.get('python', '?')} | "
                         f"{env.get('torch', '?')} | `{str(env.get('sha', ''))[:7]}` {env.get('date', '')} |")
        else:
            lines.append(f"| {title} | not run | | | |")

    lines += ["", "## GHCR deployment", ""]
    if publish:
        result = publish.get("conclusion") or publish.get("status", "unknown")
        lines.append(
            f"Latest \"Publish Images to GHCR\" run on main: **{result}** "
            f"for commit `{str(publish.get('head_sha', ''))[:7]}` ([run]({publish.get('url', '')}))."
        )
        lines += ["", "| Image | Result |", "|---|---|"]
        for tier in TIERS:
            lines.append(f"| table-synthesizers-{tier} | {publish_jobs.get(tier, 'unknown')} |")
    else:
        lines.append("No publish run found.")

    lines += ["", "## Mostly skipped", "",
              "Stages where all or most tests of a model were skipped. These are not "
              "failures, but CI did not really test the model there.", ""]
    any_skipped = False
    for model in MODELS:
        rec = state["models"].get(model) or {}
        for stage, _ in STAGES:
            cell = _label(rec.get("cells", {}).get(stage, ""))
            if _skipped_cell(cell):
                any_skipped = True
                lines.append(f"- **{model}** ({stage}): {cell}")
    if not any_skipped:
        lines.append("None.")

    lines += ["", "## Failures", ""]
    any_failed = False
    for model in MODELS:
        rec = state["models"].get(model) or {}
        for stage, _ in STAGES:
            ids = rec.get("failures", {}).get(stage, [])
            if not ids:
                continue
            any_failed = True
            lines.append(f"- **{model}** ({stage}, `{rec['sha'][:7]}`):")
            lines += [f"  - `{test_id}`" for test_id in ids[:10]]
            if len(ids) > 10:
                lines.append(f"  - and {len(ids) - 10} more")
    if not any_failed:
        lines.append("None.")
    return "\n".join(lines) + "\n"


def render(reports_dir, sha, run_url, scope="full", selected=None, previous=None, date=""):
    """(markdown, state) for one CI run on top of the previous state."""
    state = update_state(reports_dir, sha, run_url, scope, selected, previous, date)
    return render_state(state), state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reports_dir")
    parser.add_argument("--sha", required=True)
    parser.add_argument("--run-url", required=True)
    parser.add_argument("--scope", choices=["full", "models"], default="full")
    parser.add_argument("--models", default="", help="comma-separated models tested (scope models)")
    parser.add_argument("--date", default=datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    parser.add_argument("--state", default="docs/model_status.json")
    parser.add_argument("--out", default="docs/MODEL_STATUS.md")
    args = parser.parse_args()
    previous = _load_json(args.state)
    selected = [m.strip() for m in args.models.split(",") if m.strip()]
    text, state = render(args.reports_dir, args.sha, args.run_url, args.scope, selected,
                         previous, args.date)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        f.write(text)
    with open(args.state, "w") as f:
        json.dump(state, f, indent=1, sort_keys=True)
        f.write("\n")
    print(f"Wrote {args.out} and {args.state}")


if __name__ == "__main__":
    main()
