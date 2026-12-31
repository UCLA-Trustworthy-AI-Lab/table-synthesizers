"""Tests for docker/run_mode.py: one container run does one task.

TEST_<STAGE>_ON=1 runs one test stage. With no flag, the image trains one model.
"""

import importlib.util
import re
import sys
from pathlib import Path

import pytest

# The images hold this script at /usr/local/bin/stg-run, not at docker/.
pytestmark = pytest.mark.repo
_SCRIPT = Path(__file__).resolve().parents[2] / "docker" / "run_mode.py"
if not _SCRIPT.parent.is_dir():
    pytest.skip("needs docker/ from the repo checkout", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("run_mode", _SCRIPT)
run_mode = importlib.util.module_from_spec(_spec)
sys.modules["run_mode"] = run_mode
_spec.loader.exec_module(run_mode)


def _pytest_step(steps):
    return steps[-1]


def test_no_flag_trains_one_model():
    assert run_mode.plan({}, "base") == [["python", "main.py"]]


def test_a_service_mode_runs_the_service():
    assert run_mode.plan({"STG_MODE": "train"}, "gpu") == [["python", "-m", "stg.service"]]


def test_a_service_mode_and_a_test_flag_are_an_error():
    with pytest.raises(run_mode.ModeError, match="STG_MODE"):
        run_mode.plan({"STG_MODE": "train", "TEST_GPU_ON": "1"}, "gpu")


def test_flag_set_to_zero_is_off():
    assert run_mode.plan({"TEST_UNIT_ON": "0"}, "base") == [["python", "main.py"]]


def test_unit_flag_runs_only_the_unit_tests_without_repo_tests():
    steps = run_mode.plan({"TEST_UNIT_ON": "1"}, "base")
    assert len(steps) == 1
    step = _pytest_step(steps)
    assert step[:2] == ["pytest", "tests/unit"]
    assert step[step.index("-m") + 1] == "not repo"


def test_lowercase_flag_works():
    steps = run_mode.plan({"test_unit_on": "1"}, "base")
    assert _pytest_step(steps)[:2] == ["pytest", "tests/unit"]


@pytest.mark.parametrize("stage, image, path", [
    ("INTEGRATION", "base", "tests/integration"),
    ("EDGE", "gpu", "tests/integration/test_edge_cases.py"),
    ("GPU", "gpu", "tests/"),
    ("SYNTHCITY", "synthcity", "tests/"),
])
def test_stages_with_datasets_set_up_the_sandbox_first(stage, image, path):
    steps = run_mode.plan({f"TEST_{stage}_ON": "1"}, image)
    assert steps[0] == ["python", "tests/integration/setup_sandbox_datasets.py"]
    step = _pytest_step(steps)
    assert step[:2] == ["pytest", path]
    assert "not repo" in step[step.index("-m") + 1]


def test_two_flags_are_an_error():
    with pytest.raises(run_mode.ModeError, match="only one"):
        run_mode.plan({"TEST_UNIT_ON": "1", "TEST_EDGE_ON": "1"}, "base")


def test_unknown_flag_is_an_error():
    with pytest.raises(run_mode.ModeError, match="TEST_UNITS_ON"):
        run_mode.plan({"TEST_UNITS_ON": "1"}, "base")


def test_flag_value_must_be_0_or_1():
    with pytest.raises(run_mode.ModeError, match="0 or 1"):
        run_mode.plan({"TEST_UNIT_ON": "yes"}, "base")


@pytest.mark.parametrize("stage, image", [
    ("SYNTHCITY", "base"), ("UNIT", "synthcity"), ("GPU", "base"), ("EDGE", "base"),
])
def test_stage_must_belong_to_the_image(stage, image):
    with pytest.raises(run_mode.ModeError, match=f"{image} image"):
        run_mode.plan({f"TEST_{stage}_ON": "1"}, image)


def test_main_returns_2_and_runs_nothing_on_an_error(monkeypatch, capsys):
    monkeypatch.setenv("TEST_UNIT_ON", "1")
    monkeypatch.setenv("TEST_EDGE_ON", "1")
    monkeypatch.setenv("STG_IMAGE", "base")
    ran = []
    monkeypatch.setattr(run_mode.os, "execvp", lambda *a: ran.append(a))
    monkeypatch.setattr(run_mode.subprocess, "run", lambda *a, **k: ran.append(a))
    assert run_mode.main() == 2
    assert ran == []
    assert "only one" in capsys.readouterr().err


def test_main_stops_when_a_setup_step_fails(monkeypatch):
    monkeypatch.setenv("TEST_EDGE_ON", "1")
    monkeypatch.setenv("STG_IMAGE", "gpu")
    execs = []
    monkeypatch.setattr(run_mode.os, "execvp", lambda *a: execs.append(a))
    monkeypatch.setattr(run_mode.subprocess, "run",
                        lambda *a, **k: type("R", (), {"returncode": 3})())
    assert run_mode.main() == 3
    assert execs == []


def test_gpu_stage_does_not_run_the_edge_cases():
    """The EDGE stage runs the edge cases in the gpu image, so GPU skips them (#91)."""
    step = _pytest_step(run_mode.plan({"TEST_GPU_ON": "1"}, "gpu"))
    assert "--ignore-glob=**/test_edge_cases.py" in step


def test_ci_checks_the_run_modes_of_each_image():
    """Each "Check the run modes" step in CI names the stages of IMAGE_STAGES."""
    workflow = (_SCRIPT.parents[1] / ".github" / "workflows" / "ci-cd.yaml").read_text()
    found = dict(re.findall(
        r"Check the run modes of the (\w+) image\n(?:.*\n)*?\s+run: scripts/check_image_modes.sh \"\$IMAGE\" ([A-Z ]+)\n",
        workflow))
    assert {image: tuple(stages.split()) for image, stages in found.items()} == run_mode.IMAGE_STAGES


def test_each_pytest_command_in_ci_prints_the_skip_reasons():
    """-rs prints the reason of each skip, so a skip in the CI log needs no guess."""
    workflow = (_SCRIPT.parents[1] / ".github" / "workflows" / "ci-cd.yaml").read_text()
    commands = re.findall(r"pytest (?:tests|\$SELECT).*?--tb=short", workflow, flags=re.S)
    assert len(commands) >= 6
    assert all("-rs" in c.split() for c in commands), [c for c in commands if "-rs" not in c.split()]


def test_no_pytest_command_ignores_the_smote_tests():
    """SMOTE needs only the base image, so CI and the image CMD run its tests (#54)."""
    workflow = (_SCRIPT.parents[1] / ".github" / "workflows" / "ci-cd.yaml").read_text()
    commands = re.findall(r"pytest (?:tests|\$SELECT).*?--tb=short", workflow, flags=re.S)
    commands += [" ".join(step) for steps in run_mode.STAGES.values() for step in steps]
    assert [c for c in commands if "test_smote.py" in c] == []


def test_each_scheduled_workflow_says_how_to_restart_it():
    """GitHub turns off a schedule after 60 days with no activity (#57).

    Each workflow with a schedule must say so, and name "Run workflow".
    """
    workflows = sorted((_SCRIPT.parents[1] / ".github" / "workflows").glob("*.y*ml"))
    scheduled = {p.name: p.read_text() for p in workflows if "\n  schedule:" in p.read_text()}
    assert len(scheduled) >= 2, sorted(scheduled)
    missing = [name for name, text in scheduled.items()
               if not ("60 days" in text and "(see #57)" in text and '"Run workflow"' in text)]
    assert missing == []
