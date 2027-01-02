"""The status page shows the image publish of its own commit, if that publish ends in time."""
import importlib.util
import json
import re
import subprocess
from pathlib import Path

import pytest

# The images do not hold .github/ and scripts/, so leave this module out of a run in an image.
pytestmark = pytest.mark.repo

ROOT = Path(__file__).resolve().parents[2]
SHA, OLD = "a" * 40, "b" * 40


def _module():
    spec = importlib.util.spec_from_file_location("read_publish_run", ROOT / "scripts" / "read_publish_run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(number, sha, status="completed", conclusion="success"):
    return {"databaseId": number, "headSha": sha, "status": status, "conclusion": conclusion, "url": f"u/{number}"}


class GitHub:
    """gh and the clock. The publish of SHA ends after `ends` seconds (None: that publish does not exist)."""

    def __init__(self, ends, conclusion="success", broken=False):
        self.now, self.ends, self.conclusion, self.broken = 0, ends, conclusion, broken

    def sleep(self, seconds):
        self.now += seconds

    def __call__(self, *args):
        if args[:2] == ("run", "view"):
            return {"jobs": [{"name": "Build & Push (gpu)", "conclusion": "success", "status": "completed"},
                             {"name": "Other", "conclusion": "success", "status": "completed"}]}
        if "--commit" in args:
            if self.broken:
                raise subprocess.CalledProcessError(1, "gh")
            assert args[args.index("--commit") + 1] == SHA
        runs = [_run(1, OLD)]
        if self.ends is not None:
            done = self.now >= self.ends
            runs.insert(0, _run(2, SHA, "completed" if done else "in_progress", self.conclusion if done else ""))
        if "--commit" in args:
            return [r for r in runs if r["headSha"] == SHA]
        assert args[args.index("--status") + 1] == "completed"
        return [r for r in runs if r["status"] == "completed"][:1]


def _read(github):
    return _module().read(SHA, gh=github, sleep=github.sleep, limit=600, step=20)


def test_the_page_waits_for_the_publish_of_its_commit():
    github = GitHub(ends=90)
    assert _read(github) == {"status": "completed", "conclusion": "success", "head_sha": SHA, "url": "u/2",
                             "jobs": {"gpu": "success"}}
    assert github.now == 100


@pytest.mark.parametrize("ends, sha", [(0, SHA), (None, OLD)])
def test_there_is_no_wait_if_the_publish_ended_or_does_not_exist(ends, sha):
    github = GitHub(ends)
    assert _read(github)["head_sha"] == sha
    assert github.now == 0


def test_a_failed_publish_also_ends_the_wait():
    github = GitHub(ends=40, conclusion="failure")
    assert _read(github)["conclusion"] == "failure"
    assert github.now == 40


def test_the_wait_has_a_limit_and_then_the_page_shows_the_older_publish():
    github = GitHub(ends=9999)
    assert _read(github)["head_sha"] == OLD
    assert github.now == 600


def test_an_error_in_the_wait_does_not_stop_the_page():
    """The page must get the test results, also if GitHub does not answer."""
    assert _read(GitHub(ends=None, broken=True))["head_sha"] == OLD


def test_no_publish_run_writes_no_file(tmp_path):
    module = _module()
    module.main([SHA, str(tmp_path / "r" / "publish.json")], gh=lambda *a: [])
    assert not list(tmp_path.rglob("publish.json"))


def test_the_file_has_the_result(tmp_path):
    module = _module()
    github = GitHub(ends=0)
    module.main([SHA, str(tmp_path / "r" / "publish.json")], gh=github)
    assert json.loads((tmp_path / "r" / "publish.json").read_text())["head_sha"] == SHA


def test_the_workflow_uses_the_script_before_it_writes_the_page():
    text = (ROOT / ".github" / "workflows" / "ci-cd.yaml").read_text()
    call = re.search(r'python3 scripts/read_publish_run\.py "\$GITHUB_SHA" "\$REPORTS/publish\.json"', text)
    assert call and call.start() < text.index("python3 scripts/model_status.py")
