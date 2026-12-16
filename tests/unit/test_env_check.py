"""Tests for scripts/env_check.py: the checker must report a broken environment,
never crash on one."""

import importlib.util
from pathlib import Path

import pytest

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"

# The images do not hold scripts/, so leave this module out of a run in an image.
pytestmark = pytest.mark.repo
if not _SCRIPTS.is_dir():
    pytest.skip("needs scripts/ from the repo checkout", allow_module_level=True)

_SPEC = importlib.util.spec_from_file_location("env_check", _SCRIPTS / "env_check.py")
env_check = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(env_check)


def test_probe_returns_last_json_line():
    value, err = env_check.probe("print('noise'); print('[1, 2]')")
    assert err is None and value == [1, 2]


def test_probe_reports_hard_crash_instead_of_raising():
    value, err = env_check.probe("import os; os.abort()")
    assert value is None
    assert err.startswith("killed by signal")


def test_probe_reports_import_error_message():
    value, err = env_check.probe("import definitely_not_a_module_xyz")
    assert value is None
    assert "ModuleNotFoundError" in err


def test_missing_required_module_fails_and_optional_warns():
    results = env_check.check_imports(
        [("definitely_not_a_module_xyz", True), ("also_not_a_module_xyz", False), ("json", True)]
    )
    statuses = {name: status for name, status, _ in results}
    assert statuses == {
        "import definitely_not_a_module_xyz": env_check.FAIL,
        "import also_not_a_module_xyz": env_check.WARN,
        "import json": env_check.PASS,
    }


@pytest.mark.parametrize("capability, arch_list, expected", [
    ((12, 1), ["sm_90", "sm_120"], env_check.PASS),          # same-major cubin (GB10)
    ((12, 1), ["sm_90", "compute_90"], env_check.WARN),      # PTX JIT only
    ((12, 1), ["sm_80", "sm_90"], env_check.FAIL),           # no usable kernels
    ((8, 6), ["sm_80", "sm_90"], env_check.PASS),            # sm_80 runs on 8.6
    ((8, 0), ["sm_86"], env_check.FAIL),                     # newer minor cannot run on older
])
def test_cuda_arch_support(capability, arch_list, expected):
    status, _ = env_check._arch_support(capability, arch_list)
    assert status == expected


def test_exit_code_fails_only_on_fail_unless_strict():
    warn_only = [("a", env_check.PASS, ""), ("b", env_check.WARN, "")]
    assert env_check.exit_code(warn_only) == 0
    assert env_check.exit_code(warn_only, strict=True) == 1
    assert env_check.exit_code([("c", env_check.FAIL, "")]) == 1


# --- Verbose / debug output ---------------------------------------------------

_FAILING = "def inner():\n    raise ValueError('boom')\ninner()"


def test_quiet_probe_writes_nothing_to_stderr(capsys, monkeypatch):
    monkeypatch.setattr(env_check, "VERBOSITY", 0)
    env_check.probe(_FAILING, label="quiet")
    assert capsys.readouterr().err == ""


def test_verbose_failed_probe_prints_full_traceback(capsys, monkeypatch):
    monkeypatch.setattr(env_check, "VERBOSITY", 1)
    _, err = env_check.probe(_FAILING, label="failing probe")
    out = capsys.readouterr().err
    assert err == "ValueError: boom"  # the result line stays a one-line summary
    assert "failing probe" in out
    assert "Traceback (most recent call last)" in out
    assert "in inner" in out


def test_verbose_successful_probe_prints_label_and_timing_only(capsys, monkeypatch):
    monkeypatch.setattr(env_check, "VERBOSITY", 1)
    env_check.probe("print(1)", label="fine probe")
    out = capsys.readouterr().err
    assert "fine probe" in out and "ok" in out
    assert "print(1)" not in out  # source is debug-only


def test_debug_prints_probe_source_and_output(capsys, monkeypatch):
    monkeypatch.setattr(env_check, "VERBOSITY", 2)
    env_check.probe("print('noise'); print(1)", label="debug probe")
    out = capsys.readouterr().err
    assert "print('noise')" in out  # source
    assert "noise" in out.split("print('noise')", 1)[1]  # stdout, after the source


def test_debug_enables_faulthandler_in_probes(monkeypatch):
    monkeypatch.delenv("PYTHONFAULTHANDLER", raising=False)
    code = "import json, os; print(json.dumps(os.environ.get('PYTHONFAULTHANDLER')))"
    monkeypatch.setattr(env_check, "VERBOSITY", 0)
    assert env_check.probe(code)[0] is None
    monkeypatch.setattr(env_check, "VERBOSITY", 2)
    assert env_check.probe(code)[0] == "1"


@pytest.mark.parametrize("argv, level", [([], 0), (["-v"], 1), (["-vv"], 2), (["--debug"], 2)])
def test_verbosity_flags(argv, level):
    assert env_check.build_parser().parse_args(argv).verbose == level


def test_debug_env_does_not_set_torch_cpp_stacktraces():
    # TORCH_SHOW_CPP_STACKTRACES=1 makes torch 2.2.2 (macOS x86) segfault on any
    # raised torch exception, which turned the MPS float64 WARN into a FAIL.
    # Debug mode must never change check outcomes.
    assert "TORCH_SHOW_CPP_STACKTRACES" not in env_check.DEBUG_ENV


def test_crash_summary_uses_fatal_error_line(monkeypatch):
    monkeypatch.setattr(env_check, "VERBOSITY", 2)  # faulthandler on: long stderr
    code = "import os, json, numpy; os.abort()"  # numpy adds an 'Extension modules' line
    _, err = env_check.probe(code)
    assert err.startswith("killed by signal")
    assert "Fatal Python error" in err


def test_verbose_probe_line_says_error_not_failed(capsys, monkeypatch):
    # The probe line reports whether the probe raised; the check decides
    # PASS/WARN/FAIL. An optional module's missing import is a WARN in the
    # table, so the probe line must not say FAILED.
    monkeypatch.setattr(env_check, "VERBOSITY", 1)
    env_check.check_imports([("also_not_a_module_xyz", False)])
    out = capsys.readouterr().err
    assert "import also_not_a_module_xyz: error in" in out
    assert "FAILED" not in out
