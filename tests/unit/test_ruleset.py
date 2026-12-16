"""The checks that main's ruleset requires must exist as jobs in ci-cd.yaml.

The ruleset (.github/rulesets/main.json) requires checks by job name. If a
PR renames or removes one of these jobs, the old check never reports, and
no PR can merge until an admin edits the ruleset. This test fails first.
"""

import json
import re
from pathlib import Path

import pytest

# The images do not hold .github/, so leave this module out of a run in an image.
pytestmark = pytest.mark.repo

ROOT = Path(__file__).resolve().parents[2]
RULESET = ROOT / ".github" / "rulesets" / "main.json"
WORKFLOW = ROOT / ".github" / "workflows" / "ci-cd.yaml"


def required_checks():
    rules = json.loads(RULESET.read_text())["rules"]
    for rule in rules:
        if rule["type"] == "required_status_checks":
            return [c["context"] for c in rule["parameters"]["required_status_checks"]]
    return []


def job_names(text):
    """The "name:" of each job: the line with 4 spaces of indent under "jobs:".

    A regex, not a YAML parser, so the test needs no extra package. Step
    names start with "- name:" and have more indent, so they do not match.
    """
    jobs = text.split("\njobs:\n", 1)[1]
    return [name.strip().strip("'\"") for name in re.findall(r"^    name: *(.+)$", jobs, re.M)]


def test_job_names_parser():
    text = "on: push\njobs:\n  a:\n    name: Unit Tests\n    steps:\n      - name: x\n  b:\n    name: 'GPU (CPU)'\n"
    assert job_names(text) == ["Unit Tests", "GPU (CPU)"]


def test_ruleset_requires_checks():
    assert required_checks(), "main.json has no required status checks"


def test_required_checks_are_ci_jobs():
    names = set(job_names(WORKFLOW.read_text()))
    missing = [check for check in required_checks() if check not in names]
    assert not missing, (
        f"main.json requires checks that ci-cd.yaml does not have: {missing}. "
        "Update .github/rulesets/main.json, then run scripts/protect_main.sh."
    )
