"""Tests for stg.storage: one API for local paths and s3:// URIs.

The S3 tests need an S3-compatible server. They run when STG_TEST_S3_ENDPOINT
is set (scripts/check_image_modes.sh starts MinIO and sets it), and skip
otherwise.
"""

import io
import os
import uuid

import pandas as pd
import pytest

from stg import storage


# ---- URIs ------------------------------------------------------------------

@pytest.mark.parametrize("uri, scheme", [
    ("/data/in", "file"),
    ("relative/dir", "file"),
    ("file:///data/in", "file"),
    ("s3://bucket/key", "s3"),
    ("S3://bucket/key", "s3"),
])
def test_scheme(uri, scheme):
    assert storage.scheme(uri) == scheme


@pytest.mark.parametrize("uri", ["gs://bucket/key", "az://c/key", "http://host/x", "ftp://h/x"])
def test_unsupported_scheme_is_an_error(uri):
    with pytest.raises(storage.StorageError, match="not supported"):
        storage.scheme(uri)


def test_join_keeps_the_scheme_and_one_slash():
    assert storage.join("s3://b/runs/", "CTGAN", "r1") == "s3://b/runs/CTGAN/r1"
    assert storage.join("/tmp/out", "CTGAN", "r1") == os.path.join("/tmp/out", "CTGAN", "r1")
    assert storage.join("file:///tmp/out", "x.csv") == "/tmp/out/x.csv"


@pytest.mark.parametrize("uri", ["s3://", "s3:///key", "s3://bucket"])
def test_s3_uri_needs_a_bucket_and_a_key(uri):
    with pytest.raises(storage.StorageError, match="bucket and a key"):
        storage.split_s3(uri)


def test_split_s3():
    assert storage.split_s3("s3://bucket/a/b.csv") == ("bucket", "a/b.csv")


# ---- policy for local storage ----------------------------------------------

def test_local_storage_is_allowed_by_default(monkeypatch):
    monkeypatch.delenv("STG_REQUIRE_OBJECT_STORAGE", raising=False)
    storage.check_allowed("/data/in")


def test_require_object_storage_refuses_local_paths(monkeypatch):
    monkeypatch.setenv("STG_REQUIRE_OBJECT_STORAGE", "1")
    with pytest.raises(storage.StorageError, match="STG_REQUIRE_OBJECT_STORAGE"):
        storage.check_allowed("/data/in")
    storage.check_allowed("s3://bucket/key")


# ---- local files -----------------------------------------------------------

def test_local_round_trip_creates_folders(tmp_path):
    uri = str(tmp_path / "a" / "b" / "x.bin")
    storage.write_bytes(uri, b"abc")
    assert storage.exists(uri)
    assert storage.read_bytes(uri) == b"abc"


def test_write_once_refuses_to_overwrite(tmp_path):
    uri = str(tmp_path / "x.txt")
    storage.write_text(uri, "one")
    with pytest.raises(storage.StorageError, match="already exists"):
        storage.write_text(uri, "two")
    assert storage.read_text(uri) == "one"


def test_missing_file_is_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        storage.read_bytes(str(tmp_path / "nope"))


def test_csv_round_trip(tmp_path):
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    uri = str(tmp_path / "t.csv")
    storage.write_csv(df, uri)
    pd.testing.assert_frame_equal(storage.read_csv(uri), df)


def test_secret_file_variable(monkeypatch, tmp_path):
    secret = tmp_path / "key"
    secret.write_text("s3cr3t\n")
    monkeypatch.delenv("AWS_SECRET_ACCESS_KEY", raising=False)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY_FILE", str(secret))
    assert storage.env_secret("AWS_SECRET_ACCESS_KEY") == "s3cr3t"


# ---- S3 (needs a server) ---------------------------------------------------

S3_ENDPOINT = os.environ.get("STG_TEST_S3_ENDPOINT")
needs_s3 = pytest.mark.skipif(not S3_ENDPOINT, reason="STG_TEST_S3_ENDPOINT is not set")


@pytest.fixture
def bucket(monkeypatch):
    monkeypatch.setenv("AWS_ENDPOINT_URL", S3_ENDPOINT)
    name = f"stg-test-{uuid.uuid4().hex[:8]}"
    storage.s3_client().create_bucket(Bucket=name)
    return f"s3://{name}"


@needs_s3
def test_s3_round_trip(bucket):
    uri = f"{bucket}/runs/x.bin"
    assert not storage.exists(uri)
    storage.write_bytes(uri, b"abc")
    assert storage.exists(uri)
    assert storage.read_bytes(uri) == b"abc"


@needs_s3
def test_s3_write_once(bucket):
    uri = f"{bucket}/x.txt"
    storage.write_text(uri, "one")
    with pytest.raises(storage.StorageError, match="already exists"):
        storage.write_text(uri, "two")


@needs_s3
def test_s3_missing_object_is_file_not_found(bucket):
    with pytest.raises(FileNotFoundError):
        storage.read_bytes(f"{bucket}/nope")


@needs_s3
def test_s3_csv_round_trip(bucket):
    df = pd.DataFrame({"a": [1.5, 2.5]})
    storage.write_csv(df, f"{bucket}/t.csv")
    pd.testing.assert_frame_equal(storage.read_csv(f"{bucket}/t.csv"), df)
