"""The GPU stage of CI runs in parallel parts, and one job collects the results (#184).

GitHub accepts a required check that was skipped. So the job that collects the results must
always run, and it must fail if a part failed.
"""
import importlib.util
import json
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

# The images do not hold .github/ and scripts/, so leave this module out of a run in an image.
pytestmark = pytest.mark.repo

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "merge_junit.py"


def _jobs():
    """Not at import: pytest imports this module in the images too, before it leaves the tests out."""
    return yaml.safe_load((ROOT / ".github" / "workflows" / "ci-cd.yaml").read_text())["jobs"]


def _merge(*args):
    spec = importlib.util.spec_from_file_location("merge_junit", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.merge(*args)


def _report(path, *names, failed=()):
    cases = "".join(f'<testcase classname="tests.unit.test_x" name="{n}" time="1">'
                    + ('<failure message="no"/>' if n in failed else "") + "</testcase>" for n in names)
    path.write_text(f'<testsuites><testsuite name="pytest" tests="{len(names)}">{cases}</testsuite></testsuites>')
    return path


def test_the_reports_of_the_parts_become_one_report(tmp_path):
    parts = [_report(tmp_path / "a.xml", "a1", "a2", failed=["a2"]), _report(tmp_path / "b.xml", "b1"),
             _report(tmp_path / "c.xml")]   # a part with no test for this change
    _merge(tmp_path / "gpu.xml", parts)
    root = ET.parse(tmp_path / "gpu.xml").getroot()
    assert [c.get("name") for c in root.iter("testcase")] == ["a1", "a2", "b1"]
    assert len(list(root.iter("failure"))) == 1


def test_a_lost_part_is_an_error_and_gives_no_report(tmp_path):
    """The status page shows "pass" for a report with fewer tests."""
    with pytest.raises(SystemExit, match="b.xml"):
        _merge(tmp_path / "gpu.xml", [_report(tmp_path / "a.xml", "a1"), tmp_path / "b.xml"])
    assert not (tmp_path / "gpu.xml").exists()


def test_a_test_in_two_parts_is_an_error(tmp_path):
    with pytest.raises(SystemExit, match="a1"):
        _merge(tmp_path / "gpu.xml", [_report(tmp_path / "a.xml", "a1"), _report(tmp_path / "b.xml", "a1")])


def test_no_part_is_an_error(tmp_path):
    """An empty list of parts must not give an empty report."""
    with pytest.raises(SystemExit):
        _merge(tmp_path / "gpu.xml", [])


def _by_branch(output):
    """(value on main, value elsewhere) of an output of detect-changes."""
    text = _jobs()["detect-changes"]["outputs"][output]
    found = re.fullmatch(r"\$\{\{ github\.ref == 'refs/heads/main' && '([^']+)' \|\| '([^']+)' \}\}", text)
    return found.groups()


def _parts(main=True):
    return json.loads(_by_branch("gpu_parts")[0 if main else 1])


def test_main_uses_five_seeds_and_a_pull_request_one():
    """Each seed runs in its own part, so more seeds do not make the run longer (#185)."""
    seeds = [value.split(",") for value in _by_branch("quality_seeds")]
    assert seeds == [["0", "1", "2", "3", "4"], ["0"]]
    for main, own in zip((True, False), seeds):
        assert _parts(main) == [f"quality-{seed}" for seed in own] + ["models", "other"]
    assert _jobs()["gpu-test-parts"]["strategy"]["matrix"]["part"] == "${{ fromJSON(needs.detect-changes.outputs.gpu_parts) }}"
    (step,) = [s for s in _jobs()["synthcity-tests"]["steps"] if "--junitxml" in s.get("run", "")]
    assert step["env"]["STG_QUALITY_SEEDS"] == "${{ needs.detect-changes.outputs.quality_seeds }}"
    assert "-e STG_QUALITY_SEEDS " in step["run"]


def test_the_job_that_collects_the_results_always_runs_and_needs_each_part():
    job = _jobs()["gpu-tests"]
    assert job["name"] == "GPU Tests (CPU Fallback)"
    assert "gpu-test-parts" in job["needs"] and "always()" in job["if"]
    assert _jobs()["gpu-test-parts"]["strategy"]["fail-fast"] is False


@pytest.mark.parametrize("main", [True, False])
def test_the_merge_reads_the_report_of_each_part(tmp_path, main):
    (step,) = [s for s in _jobs()["gpu-tests"]["steps"] if "merge_junit.py" in s.get("run", "")]
    assert step["env"]["GPU_PARTS"] == "${{ needs.detect-changes.outputs.gpu_parts }}"
    fake = tmp_path / "python3"
    fake.write_text('#!/bin/bash\necho "$@"\n')
    fake.chmod(0o755)
    out = subprocess.run([shutil.which("bash"), "-e", "-c", step["run"]], capture_output=True, text=True, check=True,
                         env={"GPU_PARTS": json.dumps(_parts(main)), "PATH": str(tmp_path)}).stdout   # no other program: an image has no jq
    assert out.split()[1:] == ["reports/gpu.xml"] + [f"reports/gpu-part-{part}.xml" for part in _parts(main)]


@pytest.mark.parametrize("result, code", [("success", 0), ("failure", 1), ("cancelled", 1), ("skipped", 1), ("", 1)])
def test_only_success_of_all_parts_is_accepted(result, code):
    (gate,) = [s for s in _jobs()["gpu-tests"]["steps"] if "PARTS" in s.get("env", {})]
    assert gate["env"]["PARTS"] == "${{ needs.gpu-test-parts.result }}" and gate["if"] == "always()"
    run = subprocess.run(["bash", "-e", "-c", gate["run"]], env={"PARTS": result, "PATH": "/usr/bin:/bin"})
    assert run.returncode == code


def test_each_part_selects_different_test_files(tmp_path):
    """Run the script of the step with a docker that only shows its arguments."""
    (step,) = [s for s in _jobs()["gpu-test-parts"]["steps"] if "--junitxml" in s.get("run", "")]
    fake = tmp_path / "docker"
    fake.write_text('#!/bin/bash\necho "$@" > "$ARGS"; printf "%s\\n" "${@: -1}"\n')
    fake.chmod(0o755)
    script = step["run"].replace("${{ github.workspace }}", "/repo")
    assert "${{" not in script
    named = {}
    for part in _parts():
        out = subprocess.run(["bash", "-e", "-c", script], capture_output=True, text=True, check=True,
                             env={"PART": part, "IMAGE": "x", "PYTEST_SELECT": "", "ARGS": str(tmp_path / "args"), "PATH": f"{tmp_path}:/usr/bin:/bin"}).stdout
        assert f"--junitxml=reports/gpu-part-{part}.xml" in out
        seed = part[-1] if part.startswith("quality-") else "0"
        assert f"-e STG_QUALITY_SEEDS={seed} " in (tmp_path / "args").read_text()
        words = out.split("--junitxml")[0].replace("'", "").split()
        named[part] = {w for w in words if w.startswith("tests/")}, {w.split("=")[1] for w in words
                                                                     if w.startswith("--ignore=")}
    files, ignored = named.pop("other")
    for seed in "1234":   # the same file with other seeds
        assert named.pop(f"quality-{seed}") == named["quality-0"]
    assert files == {"tests/"}   # so a new test file always runs
    others = [f for paths, _ in named.values() for f in paths]
    assert ignored == set(others) and len(others) == len(set(others))
    assert all((ROOT / f).is_file() for f in others)


TEST_JOBS = {"unit-tests", "integration-tests", "edge-case-tests", "gpu-test-parts", "synthcity-tests"}


def test_no_test_job_waits_for_another_one():
    """The wait for the unit tests made a full run 11 minutes longer (#184)."""
    jobs = _jobs()
    running = {name for name, job in jobs.items() if any("--junitxml" in s.get("run", "") for s in job["steps"])}
    assert running == TEST_JOBS   # a new test job must follow this rule too
    for name in TEST_JOBS:
        needs = jobs[name]["needs"]
        assert ([needs] if isinstance(needs, str) else needs) == ["detect-changes"], name


def test_the_status_page_waits_for_each_test_job():
    """Without the report of a job, the page would keep the old result of its stage."""
    assert (TEST_JOBS - {"gpu-test-parts"}) | {"gpu-tests"} <= set(_jobs()["model-status"]["needs"])


def test_the_reports_of_the_parts_do_not_go_to_the_status_page():
    names = [s["with"]["name"] for s in _jobs()["gpu-test-parts"]["steps"] if "upload-artifact" in s.get("uses", "")]
    assert names == ["gpu-part-${{ matrix.part }}"], json.dumps(names)


def test_the_edge_case_tests_run_four_at_a_time():
    """One thread for each worker: four workers with four threads each would compete for the four CPUs."""
    run = next(s["run"] for s in _jobs()["edge-case-tests"]["steps"] if "--junitxml" in s.get("run", ""))
    assert re.search(r"pytest tests/integration/test_edge_cases\.py -n 4 ", run)
    assert "-e OMP_NUM_THREADS=1" in run and "-e MKL_NUM_THREADS=1" in run
    assert re.search(r"uv pip install \S* ?pytest-xdist==[\d.]+ execnet==[\d.]+ && pytest", run)   # exact versions
