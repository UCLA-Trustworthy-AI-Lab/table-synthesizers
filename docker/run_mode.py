#!/usr/bin/env python
"""Run one task in a table-synthesizers image. This is the default CMD.

Set one flag to 1 to run one test stage. Each image runs only its own stages:

    base       TEST_UNIT_ON, TEST_INTEGRATION_ON
    gpu        TEST_GPU_ON, TEST_EDGE_ON
    synthcity  TEST_SYNTHCITY_ON

With no flag, the image trains one model with /app/main.py. main.py reads
SYNTHESIZER_CONFIG_PATH, TRANSFORMED_DATA_PATH and SYNTHESIZER_OUTPUT_PATH.

With STG_MODE=train, sample or probe, the image runs the service instead
(src/stg/service.py). It uses folders only, and it keeps the trained model.

Give extra pytest options in PYTEST_ADDOPTS. A command after the image name
(docker run <image> <command>) replaces this script.
"""

import os
import re
import subprocess
import sys

_IGNORE_SYNTHCITY = [
    "--ignore-glob=**/test_arf.py",
    "--ignore-glob=**/test_bayesian_network.py",
    "--ignore-glob=**/test_great.py",
    "--ignore-glob=**/test_nflow.py",
]
_SANDBOX = ["python", "tests/integration/setup_sandbox_datasets.py"]
_PYTEST = ["-v", "--tb=short"]

# The same tests as the CI job of each stage, without the "repo" tests.
STAGES = {
    "UNIT": [["pytest", "tests/unit", "-m", "not repo", *_IGNORE_SYNTHCITY, *_PYTEST]],
    "INTEGRATION": [_SANDBOX, ["pytest", "tests/integration", "-m", "not repo",
                               "--ignore-glob=**/test_edge_cases.py",
                               "--ignore-glob=**/test_aim_integration.py", *_PYTEST]],
    "EDGE": [_SANDBOX, ["pytest", "tests/integration/test_edge_cases.py", "-m", "not repo", *_PYTEST]],
    # The EDGE stage runs the edge cases, so the GPU stage skips them (#91).
    "GPU": [_SANDBOX, ["pytest", "tests/", "-m", "not synthcity and not repo",
                       *_IGNORE_SYNTHCITY, "--ignore-glob=**/test_edge_cases.py", *_PYTEST]],
    "SYNTHCITY": [_SANDBOX, ["pytest", "tests/", "-m", "(synthcity or edge_synthcity) and not repo",
                             *_PYTEST]],
}
IMAGE_STAGES = {
    "base": ("UNIT", "INTEGRATION"),
    # The edge cases run in the gpu image. It has every model that is not a
    # synthcity model (#91).
    "gpu": ("GPU", "EDGE"),
    "synthcity": ("SYNTHCITY",),
}
TRAIN = [["python", "main.py"]]
SERVICE = [["python", "-m", "stg.service"]]
_FLAG = re.compile(r"^TEST_(\w+?)_ON$", re.IGNORECASE)


class ModeError(Exception):
    """The flags do not select exactly one task."""


def _flags(stages):
    return ", ".join(f"TEST_{s}_ON" for s in stages)


def plan(env, image):
    """Return the commands for one task. The last command replaces this process."""
    on = []
    for name, value in sorted(env.items()):
        match = _FLAG.match(name)
        if not match:
            continue
        stage = match.group(1).upper()
        if stage not in STAGES:
            raise ModeError(f"{name} is not a known flag. Use one of: {_flags(STAGES)}.")
        if value in ("", "0"):
            continue
        if value != "1":
            raise ModeError(f"{name} must be 0 or 1, not {value!r}.")
        on.append(stage)
    if len(on) > 1:
        raise ModeError(f"Set only one TEST_<STAGE>_ON flag to 1. Now set: {_flags(on)}.")
    if on and env.get("STG_MODE"):
        raise ModeError(f"Set STG_MODE or {_flags(on)}, not both.")
    if not on:
        return SERVICE if env.get("STG_MODE") else TRAIN
    stage = on[0]
    if stage not in IMAGE_STAGES.get(image, ()):
        allowed = _flags(IMAGE_STAGES[image]) if image in IMAGE_STAGES else "none"
        raise ModeError(f"The {image or 'unknown'} image cannot run TEST_{stage}_ON. "
                        f"This image can run: {allowed}.")
    return STAGES[stage]


def main():
    try:
        steps = plan(os.environ, os.environ.get("STG_IMAGE", ""))
    except ModeError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    for step in steps[:-1]:
        code = subprocess.run(step).returncode
        if code:
            return code
    print("+ " + " ".join(steps[-1]), file=sys.stderr, flush=True)
    os.execvp(steps[-1][0], steps[-1])
    return 0  # only when execvp is replaced in a test


if __name__ == "__main__":
    sys.exit(main())
