#!/usr/bin/env python3
"""Write the result of the "Publish Images to GHCR" run for the status page.

    python3 scripts/read_publish_run.py <commit> <publish.json>

The publish and the tests start at the same time. If the publish of this commit still runs,
wait for it, or the page shows the publish of an older commit. After the limit, or if this
commit has no publish, the file has the newest completed publish on main.
"""
import json
import os
import re
import subprocess
import sys
import time

LIMIT = 600   # seconds. The job holds the CI slot of main, so do not wait long.
STEP = 20
RUNS = ("run", "list", "--workflow", "publish-images.yaml", "--branch", "main")


def _gh(*args):
    return json.loads(subprocess.check_output(["gh", *args]))


def wait(sha, gh, sleep, limit, step):
    """Return when no publish of this commit runs, or after the limit."""
    for waited in range(0, limit + 1, step):
        try:
            runs = gh(*RUNS, "--commit", sha, "--json", "databaseId,status,url")
        except (subprocess.CalledProcessError, ValueError) as err:
            # The page must get the test results, so an error here only ends the wait.
            print(f"Cannot read the publish of {sha[:7]}: {err}")
            return
        running = [r for r in runs if r["status"] != "completed"]
        if not running:
            print(f"Publish runs of {sha[:7]}: {len(runs)}, all completed, after {waited} s")
            return
        if waited + step <= limit:
            sleep(step)
    print(f"The publish of {sha[:7]} still runs after {limit} s: {running[0]['url']}")


def read(sha, gh=_gh, sleep=time.sleep, limit=LIMIT, step=STEP):
    wait(sha, gh, sleep, limit, step)
    runs = gh(*RUNS, "--status", "completed", "--limit", "1", "--json", "databaseId,headSha,status,conclusion,url")
    if not runs:
        return None
    run = runs[0]
    tiers = {}
    for job in gh("run", "view", str(run["databaseId"]), "--json", "jobs")["jobs"]:
        m = re.search(r"\((\w+)\)", job["name"])
        if m:
            tiers[m.group(1)] = job["conclusion"] or job["status"]
    return {"status": run["status"], "conclusion": run["conclusion"], "head_sha": run["headSha"],
            "url": run["url"], "jobs": tiers}


def main(argv, gh=_gh):
    sha, path = argv
    result = read(sha, gh=gh)
    if result is None:
        print("No publish run found")
        return
    print(f"The page shows the publish of {result['head_sha'][:7]}: {result['conclusion']}")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main(sys.argv[1:])
