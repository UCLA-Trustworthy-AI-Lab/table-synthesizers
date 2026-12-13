#!/usr/bin/env python3
"""Write docs/MODEL_STATUS.md: CI test status for each model.

CI calls this on every push to main after the test stages finish. Input is
a directory of pytest JUnit XML reports and small JSON files:

  <stage>.xml        pytest --junitxml output; stage is unit, integration,
                     edge or gpu
  <stage>-env.json   {"image": ..., "python": ..., "torch": ...} for the
                     image that ran the stage
  publish.json       the latest "Publish Images to GHCR" run on main:
                     {"conclusion", "head_sha", "url", "jobs": {tier: result}}

Usage:
  python scripts/model_status.py REPORTS_DIR --sha SHA --run-url URL \
      [--out docs/MODEL_STATUS.md]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# Models in README.md order, then registered models the README does not list.
README_MODELS = [
    "Identity", "TVAE", "SMOTE", "CART", "DPCART", "AIM",
    "TabDDPM", "AutoDiff", "CTGAN", "PATECTGAN", "TabSyn", "LTM_VAE",
    "ARF", "NFlow", "BayesianNetwork", "GREAT",
]
OTHER_MODELS = ["TabDiff", "TabPFGen", "GaussianCopula", "TabPFNUnsupervised", "CLLM"]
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

# Test modules that test one model. Exact module names only: substring
# matches would give PATECTGAN tests to CTGAN and DPCART tests to CART.
MODULE_MODEL = {
    "test_identity_integration": "Identity", "test_identity_unit": "Identity",
    "test_ctgan": "CTGAN", "test_ctgan_integration": "CTGAN",
    "test_patectgan": "PATECTGAN", "test_patectgan_integration": "PATECTGAN",
    "test_tvae": "TVAE", "test_tvae_integration": "TVAE",
    "test_cart": "CART", "test_cart_integration": "CART",
    "test_dpcart": "DPCART", "test_dpcart_integration": "DPCART",
    "test_smote": "SMOTE", "test_smote_integration": "SMOTE",
    "test_aim": "AIM", "test_aim_integration": "AIM",
    "test_tabddpm": "TabDDPM", "test_tabddpm_integration": "TabDDPM",
    "test_autodiff": "AutoDiff", "test_autodiff_integration": "AutoDiff",
    "test_tabsyn": "TabSyn", "test_tabsyn_integration": "TabSyn", "test_tabsyn_fixed": "TabSyn",
    "test_ltm_vae": "LTM_VAE",
    "test_arf": "ARF", "test_arf_integration": "ARF",
    "test_nflow": "NFlow", "test_nflow_integration": "NFlow",
    "test_bayesian_network": "BayesianNetwork",
    "test_bayesian_network_integration": "BayesianNetwork",
    "test_great": "GREAT", "test_great_integration": "GREAT",
    "test_tabdiff": "TabDiff", "test_tabdiff_integration": "TabDiff",
    "test_tabpfgen": "TabPFGen", "test_tabpfgen_integration": "TabPFGen",
    "test_gaussian_copula": "GaussianCopula",
    "test_gaussian_copula_integration": "GaussianCopula",
    "test_tabpfn_unsupervised": "TabPFNUnsupervised",
    "test_cllm": "CLLM",
}

# CI skips these test files with --ignore-glob (see .github/workflows/ci-cd.yaml),
# and no CI job builds the synthcity image.
EXCLUDED_FROM_CI = {"SMOTE", "ARF", "BayesianNetwork", "GREAT", "NFlow"}

STAGES = [
    ("unit", "Unit"),
    ("integration", "Integration"),
    ("edge", "Edge cases"),
    ("gpu", "GPU image (CPU)"),
]
TIERS = ["base", "gpu", "synthcity"]

_MODEL_SET = set(MODELS)


@dataclass
class Counts:
    passed: int = 0
    failed: int = 0
    skipped: int = 0
    failures: List[str] = field(default_factory=list)


def _module(classname: str) -> Optional[str]:
    mods = [part for part in classname.split(".") if part.startswith("test_")]
    return mods[-1] if mods else None


def model_for_case(classname: str, name: str) -> Optional[str]:
    """Return the model that a JUnit test case tests, or None."""
    match = re.search(r"\[(.*)\]$", name)
    if match:
        for token in match.group(1).split("-"):
            candidate = re.sub(r"\d+$", "", token)
            if candidate in _MODEL_SET:
                return candidate
    return MODULE_MODEL.get(_module(classname) or "")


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
                counts.skipped += 1
            else:
                counts.passed += 1
        results[stage] = per_model
    return results


def _cell(stage_results: Optional[Dict[str, Counts]], model: str) -> str:
    if stage_results is None:
        return "not run"
    counts = stage_results.get(model)
    if counts is None:
        return "excluded from CI" if model in EXCLUDED_FROM_CI else "no tests"
    ran = counts.passed + counts.failed
    if counts.failed:
        text = f"FAIL {counts.failed} of {ran}"
    elif ran:
        text = f"pass {counts.passed}"
    else:
        text = "skipped"
    if counts.skipped and ran:
        text += f", {counts.skipped} skipped"
    return text


def _load_json(path: str) -> Optional[dict]:
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f)


def render(reports_dir: str, sha: str, run_url: str) -> str:
    results = collect(reports_dir)
    publish = _load_json(os.path.join(reports_dir, "publish.json"))
    lines = [
        "# Model status",
        "",
        "<!-- Generated by scripts/model_status.py in CI. Do not edit by hand. -->",
        "",
        f"CI writes this file after each push to main. Commit: `{sha[:7]}`. "
        f"CI run: [{run_url.rsplit('/', 1)[-1]}]({run_url}).",
        "",
        "Each test cell shows the tests for that model in one CI stage: "
        "`pass N`, `FAIL F of N`, `skipped` (all tests skipped, usually because "
        "an optional dependency is missing), `no tests`, `excluded from CI` "
        "(CI skips the model's test files), or `not run` (the stage did not run). "
        "LTM_VAE has no code on main.",
        "",
        "## Models",
        "",
        "| Model | In README | Images | " + " | ".join(title for _, title in STAGES) + " | GHCR |",
        "|---|---|---|" + "---|" * len(STAGES) + "---|",
    ]
    publish_jobs = (publish or {}).get("jobs", {})
    for model in MODELS:
        tiers = [t.strip() for t in IMAGES.get(model, "").split(",") if t.strip()]
        ghcr = ", ".join(f"{t}: {publish_jobs.get(t, 'unknown')}" for t in tiers) or "unknown"
        cells = [_cell(results.get(stage), model) for stage, _ in STAGES]
        readme = "yes" if model in README_MODELS else "no"
        lines.append(f"| {model} | {readme} | {', '.join(tiers)} | " + " | ".join(cells) + f" | {ghcr} |")

    lines += ["", "## Images", "", "| CI stage | Image | Python | torch |", "|---|---|---|---|"]
    for stage, title in STAGES:
        env = _load_json(os.path.join(reports_dir, f"{stage}-env.json"))
        if env:
            lines.append(f"| {title} | `{env.get('image', '?')}` | {env.get('python', '?')} | {env.get('torch', '?')} |")
        else:
            lines.append(f"| {title} | not run | | |")

    lines += ["", "## GHCR deployment", ""]
    if publish:
        lines.append(
            f"Latest \"Publish Images to GHCR\" run on main: **{publish.get('conclusion') or publish.get('status', 'unknown')}** "
            f"for commit `{str(publish.get('head_sha', ''))[:7]}` ([run]({publish.get('url', '')}))."
        )
        lines.append("")
        lines.append("| Image | Result |")
        lines.append("|---|---|")
        for tier in TIERS:
            lines.append(f"| table-synthesizers-{tier} | {publish_jobs.get(tier, 'unknown')} |")
    else:
        lines.append("No publish run found.")

    failed = [(m, s, c) for s, _ in STAGES for m, c in sorted(results.get(s, {}).items()) if c.failed]
    lines += ["", "## Failures", ""]
    if not failed:
        lines.append("None.")
    for model, stage, counts in failed:
        lines.append(f"- **{model}** ({stage}):")
        for test_id in counts.failures[:10]:
            lines.append(f"  - `{test_id}`")
        if len(counts.failures) > 10:
            lines.append(f"  - and {len(counts.failures) - 10} more")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reports_dir")
    parser.add_argument("--sha", required=True)
    parser.add_argument("--run-url", required=True)
    parser.add_argument("--out", default="docs/MODEL_STATUS.md")
    args = parser.parse_args()
    text = render(args.reports_dir, args.sha, args.run_url)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        f.write(text)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
