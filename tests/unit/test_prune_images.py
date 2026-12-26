"""The image cleanup must keep every part of the images that it keeps (#51)."""
import importlib.util
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

# The images do not hold scripts/, so leave this module out of a run in an image.
pytestmark = pytest.mark.repo

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "prune_images.py"
NOW = datetime(2026, 12, 26, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def prune():
    spec = importlib.util.spec_from_file_location("prune_images", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Registry:
    """Each image is one tagged index and two parts without a tag, as buildx pushes them."""

    def __init__(self):
        self.versions, self.parts = [], {}

    def add(self, name, hours_old, *tags, parts=None):
        created = (NOW - timedelta(hours=hours_old)).isoformat().replace("+00:00", "Z")
        parts = [f"{name}-amd64", f"{name}-attestation"] if parts is None else parts
        for digest, its_tags in [*((p, []) for p in parts), (name, list(tags))]:
            if digest not in {v["name"] for v in self.versions}:
                self.versions.append({"id": len(self.versions), "name": digest, "created_at": created,
                                      "metadata": {"container": {"tags": its_tags}}})
        self.parts[name] = parts

    def left(self, prune, keep=3):
        deleted = {v["name"] for v in prune.to_delete(self.versions, self.parts.__getitem__, keep, NOW)}
        return {v["name"] for v in self.versions} - deleted


@pytest.fixture
def registry():
    registry = Registry()
    for number in range(1, 6):   # i5 is the newest
        registry.add(f"i{number}", 100 - number, f"sha-{number}", *(["latest"] if number == 5 else []))
    return registry


def whole(*names):
    return {n + part for n in names for part in ("", "-amd64", "-attestation")}


def test_the_newest_images_stay_with_all_their_parts(prune, registry):
    assert registry.left(prune) == whole("i3", "i4", "i5")


def test_release_images_stay_and_do_not_count(prune, registry):
    registry.add("release", 1000, "v0.1.0")
    assert registry.left(prune) == whole("i3", "i4", "i5", "release")


def test_latest_stays_when_it_is_old(prune, registry):
    registry.versions[-1]["metadata"]["container"]["tags"] = ["sha-5"]
    registry.add("old", 1000, "latest")
    assert registry.left(prune) == whole("i4", "i5", "old")


def test_a_part_that_a_kept_image_also_uses_stays(prune, registry):
    registry.add("i6", 1, "sha-6", parts=["i1-amd64", "i6-attestation"])
    assert "i1-amd64" in registry.left(prune) and "i1" not in registry.left(prune)


def test_parts_of_no_image_go_only_after_a_day(prune, registry):
    registry.add("moved", 200, parts=[])
    registry.add("upload-in-progress", 0, parts=[])
    left = registry.left(prune)
    assert "upload-in-progress" in left and "moved" not in left


def test_no_latest_is_an_error(prune, registry):
    registry.versions[-1]["metadata"]["container"]["tags"] = ["sha-5"]
    with pytest.raises(SystemExit, match="latest"):
        registry.left(prune)


def test_keep_must_be_at_least_1(prune, registry):
    with pytest.raises(SystemExit, match="keep"):
        registry.left(prune, keep=0)


def test_on_this_machine_only_the_newest_build_of_each_image_stays(prune):
    repo = "ghcr.io/ucla-trustworthy-ai-lab/table-synthesizers-"
    old, new = "2026-12-24 10:00:00 -0800 PST", "2026-12-26 10:00:00 -0800 PST"
    rows = [(repo + "base", "<none>", "a", old), (repo + "base", "latest", "b", new), (repo + "base", "sha-2", "b", new),
            (repo + "gpu", "sha-1", "c", old), (repo + "gpu", "v0.1.0", "c", old), (repo + "gpu", "latest", "d", new),
            (repo + "synthcity", "latest", "e", old), ("postgres", "<none>", "f", old)]
    assert prune.local_to_delete(rows, keep=1) == ["a", repo + "gpu:sha-1", repo + "gpu:v0.1.0"]
