#!/usr/bin/env python3
"""Delete old images of this project, on GHCR or on this machine (#51).

    scripts/prune_images.py                     # GHCR: show what would go, keep 3
    scripts/prune_images.py --delete            # GHCR: delete it
    scripts/prune_images.py --local             # this machine: show, keep 1
    scripts/prune_images.py --local --delete    # this machine: delete

GHCR keeps the newest images of main, latest, and each release image (v*). A
release does not count. GHCR lists an image as one tagged index and some parts
without a tag. If a part goes, a pull of the image fails, so the script reads each
index first. GH_TOKEN needs the scope read:packages, and delete:packages for --delete.
"""

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

OWNER = "UCLA-Trustworthy-AI-Lab"
IMAGES = ("table-synthesizers-base", "table-synthesizers-gpu", "table-synthesizers-synthcity")
RELEASE = re.compile(r"v\d")
# A push sends the parts first and the index last. Do not delete the parts of a push that runs.
ORPHAN_AGE = timedelta(days=1)
INDEX_TYPES = ("application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.list.v2+json, "
               "application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json")


def _tags(version):
    return version["metadata"]["container"]["tags"]


def _created(version):
    return datetime.fromisoformat(version["created_at"].replace("Z", "+00:00"))


def to_delete(versions, parts_of, keep, now):
    """The versions to delete. parts_of(digest) gives the digests that an index lists."""
    if keep < 1:
        raise SystemExit("--keep must be at least 1.")
    tagged = sorted((v for v in versions if _tags(v)), key=_created, reverse=True)
    if not any("latest" in _tags(v) for v in tagged):
        raise SystemExit("No image has the tag latest, so nothing is deleted.")
    releases = [v for v in tagged if any(RELEASE.match(t) for t in _tags(v))]
    others = [v for v in tagged if v not in releases]
    # latest takes one of the places, also when it is not the newest.
    others.sort(key=lambda v: "latest" not in _tags(v))
    kept, old = releases + others[:keep], others[keep:]
    needed = {v["name"] for v in kept} | {p for v in kept for p in parts_of(v["name"])}
    gone = {v["name"] for v in old} | {p for v in old for p in parts_of(v["name"])}
    # The indexes first: if the run stops, no index is left without its parts.
    return sorted((v for v in versions if v["name"] not in needed and (
        v["name"] in gone or (not _tags(v) and now - _created(v) > ORPHAN_AGE))), key=lambda v: not _tags(v))


def local_to_delete(rows, keep):
    """The images to delete, from (repository, tag, id, creation time) rows of docker images.

    docker rmi refuses the id of an image with two tags, so use the tags if there are any.
    """
    if keep < 1:
        raise SystemExit("--keep must be at least 1.")
    delete = []
    for image in IMAGES:
        own = [row for row in rows if row[0].split("/")[-1] == image]
        newest = sorted({(created, i) for _, _, i, created in own}, reverse=True)[:keep]
        delete += [i if tag == "<none>" else f"{repo}:{tag}" for repo, tag, i, created in own if (created, i) not in newest]
    return delete


def _request(url, token, method="GET", accept="application/vnd.github+json"):
    request = urllib.request.Request(url, method=method, headers={"Authorization": f"Bearer {token}", "Accept": accept})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def _versions(url, token):
    versions, page = [], 1
    while True:
        batch = json.loads(_request(f"{url}?per_page=100&page={page}", token))
        versions += batch
        if len(batch) < 100:
            return versions
        page += 1


def prune_ghcr(keep, delete):
    token = os.environ.get("GH_TOKEN")
    if not token:
        raise SystemExit("Set GH_TOKEN.")
    registry_token = base64.b64encode(token.encode()).decode()
    for image in IMAGES:
        url = f"https://api.github.com/orgs/{OWNER}/packages/container/{urllib.parse.quote(image)}/versions"

        def parts_of(digest):
            manifest = f"https://ghcr.io/v2/{OWNER.lower()}/{image}/manifests/{digest}"
            return [m["digest"] for m in json.loads(_request(manifest, registry_token, accept=INDEX_TYPES)).get("manifests", [])]

        versions = _versions(url, token)
        old = to_delete(versions, parts_of, keep, datetime.now(timezone.utc))
        left = [", ".join(_tags(v)) for v in versions if _tags(v) and v not in old]
        print(f"{image}: {'delete' if delete else 'would delete'} {len(old)} of {len(versions)} versions "
              f"({sum(bool(_tags(v)) for v in old)} images). Kept: {'; '.join(left)}")
        print("  Old:", " ".join(t for v in old for t in _tags(v)) or "none", flush=True)
        for version in old if delete else []:
            _request(f"{url}/{version['id']}", token, method="DELETE")


def prune_local(keep, delete):
    out = subprocess.run(["docker", "images", "--no-trunc", "--format", "{{.Repository}}\t{{.Tag}}\t{{.ID}}\t{{.CreatedAt}}"],
                         check=True, capture_output=True, text=True).stdout
    old = local_to_delete([line.split("\t") for line in out.splitlines()], keep)
    print(f"{'delete' if delete else 'would delete'} {len(old)} images on this machine", *old, sep="\n  ")
    if delete and old:
        # No --force: Docker then refuses an image that a container uses.
        return subprocess.run(["docker", "rmi", *old]).returncode
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--local", action="store_true", help="the images on this machine, not GHCR")
    parser.add_argument("--keep", type=int, help="how many images to keep (default: 3 on GHCR, 1 with --local)")
    parser.add_argument("--delete", action="store_true", help="delete; without this, only show")
    args = parser.parse_args()
    keep = args.keep if args.keep is not None else (1 if args.local else 3)
    return (prune_local if args.local else prune_ghcr)(keep, args.delete) or 0


if __name__ == "__main__":
    sys.exit(main())
