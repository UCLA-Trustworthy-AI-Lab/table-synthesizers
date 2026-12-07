"""Tests for scripts/env_check.py: the checker must report a broken environment,
never crash on one."""

import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "env_check", Path(__file__).resolve().parents[2] / "scripts" / "env_check.py"
)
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
