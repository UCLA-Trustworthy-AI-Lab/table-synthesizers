#!/usr/bin/env python3
"""Run the unit and edge-case tests of the models changed since a git ref.

Uses the same selection as CI (tests/model_map.py): a change to shared code
runs every test; otherwise only the changed models' tests run.

Usage:
    python tests/run_changed_models.py [base_ref]     # default: origin/main

Exit code: pytest's exit code (0 when nothing needs testing).
"""
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_map  # noqa: E402

IGNORE = ["test_arf.py", "test_bayesian_network.py", "test_great.py",
          "test_nflow.py", "test_smote.py"]


def main() -> int:
    base_ref = sys.argv[1] if len(sys.argv) > 1 else "origin/main"
    changed = subprocess.check_output(
        ["git", "diff", "--name-only", base_ref], text=True).splitlines()
    scope, models = model_map.select(changed)
    print(f"Scope: {scope} {','.join(models)}")
    if scope == "none":
        print("Nothing to test.")
        return 0
    cmd = ["pytest", "tests/unit", "tests/integration/test_edge_cases.py", "-v", "--tb=short"]
    cmd += [f"--ignore-glob=**/{name}" for name in IGNORE]
    if scope == "models":
        cmd += ["--models", ",".join(models)]
    print("$ " + " ".join(cmd))
    rc = subprocess.run(cmd).returncode
    return 0 if rc == 5 else rc      # 5: no tests selected


if __name__ == "__main__":
    sys.exit(main())
