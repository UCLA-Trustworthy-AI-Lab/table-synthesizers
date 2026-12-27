"""Text that a contributor writes must not become a part of a shell script in a workflow.

GitHub puts the value of ${{ ... }} into the script before the shell reads it. So a PR title
such as $(command) runs that command. Give the value in `env:` and use "$NAME" in the script.
"""
import json
import os
import re
import subprocess
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

# The images do not hold .github/, so leave this module out of a run in an image.
pytestmark = pytest.mark.repo

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
# A person writes these values. (The author of an event is a login, but it is not needed inline.)
WRITTEN = re.compile(r"\$\{\{[^}]*(github\.head_ref|inputs\.|github\.event\.\S*"
                     r"(title|body|head\.ref|head_ref|label|message|name|login|email))[^}]*\}\}")


def _steps():
    for path in sorted(WORKFLOWS.glob("*.y*ml")):
        for job in yaml.safe_load(path.read_text())["jobs"].values():
            for step in job.get("steps", []):
                yield path.name, step


def test_no_script_holds_text_from_a_contributor():
    found = [(name, m.group(0)) for name, step in _steps()
             for m in WRITTEN.finditer(step.get("run", ""))]
    assert found == []


@pytest.mark.parametrize("title", ['say "done" now', "$(touch hacked) `touch hacked`", "a\\nb '; touch hacked; '",
                                   "<!channel> & co", "plain"])
def test_the_slack_message_holds_the_title_as_text(title, tmp_path):
    (step,) = [s for name, s in _steps() if name == "slack-notify.yml"]
    (tmp_path / "curl").write_text('#!/bin/bash\nprintf "%s\\0" "$@" > "$OUT"\n')
    (tmp_path / "curl").chmod(0o755)
    env = {"PATH": f"{tmp_path}:{os.environ['PATH']}", "OUT": str(tmp_path / "args"),
           "SLACK_WEBHOOK_URL": "https://hook.invalid/x", "ACTION": "closed", "MERGED": "true", "REPO": "o/r",
           "TITLE": title, "AUTHOR": "someone", "LINK": "https://example.invalid/1"}
    assert set(step["env"]) == set(env) - {"PATH", "OUT"}
    subprocess.run(["bash", "-e", "-c", step["run"]], env=env, cwd=tmp_path, check=True)
    args = (tmp_path / "args").read_text().split("\0")
    text = json.loads(args[args.index("--data") + 1])["text"]
    shown = title.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    assert text.splitlines() == ["🚀 *PR merged* in `o/r`", f"*Title:* {shown}", "*Author:* someone",
                                 "*Link:* https://example.invalid/1"]
    assert not (tmp_path / "hacked").exists()
