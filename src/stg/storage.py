"""One API to read and write run files on local storage or S3-compatible storage.

A location is a local path, a ``file://`` URI, or an ``s3://bucket/key`` URI.
S3 works with AWS S3 and with S3-compatible storage (MinIO, Ceph, R2 and
others). For a storage that is not AWS, set ``AWS_ENDPOINT_URL``.

Credentials come only from the environment: the standard ``AWS_*`` variables,
an IAM role, or a secret file named by ``AWS_ACCESS_KEY_ID_FILE`` and
``AWS_SECRET_ACCESS_KEY_FILE`` (Docker and Kubernetes secrets).

Local storage is for demos and proofs of concept. Set
``STG_REQUIRE_OBJECT_STORAGE=1`` to refuse local paths, for example in a
production deployment.

Writes are write-once: a write to a location that exists raises
``StorageError``, so a run never overwrites the output of another run.
"""

import io
import os
from urllib.parse import urlparse

SUPPORTED = ("file", "s3")


class StorageError(Exception):
    """The location is not valid, not allowed, or already exists."""


# ---- locations -------------------------------------------------------------

def scheme(uri):
    """Return "file" or "s3". Raise StorageError for other schemes."""
    parsed = urlparse(str(uri))
    name = parsed.scheme.lower()
    if name == "" or (len(name) == 1 and os.name == "nt"):
        return "file"
    if name not in SUPPORTED:
        raise StorageError(
            f"The scheme {name}:// in {uri!r} is not supported. "
            "Use a local path or an s3:// URI (AWS S3, MinIO and other S3-compatible storage).")
    return name


def is_local(uri):
    return scheme(uri) == "file"


def local_path(uri):
    """The file system path of a local location."""
    uri = str(uri)
    return urlparse(uri).path if uri.lower().startswith("file://") else uri


def split_s3(uri):
    """Return (bucket, key) for an s3:// URI."""
    parsed = urlparse(str(uri))
    key = parsed.path.lstrip("/")
    if not parsed.netloc or not key:
        raise StorageError(f"{uri!r} must name a bucket and a key: s3://<bucket>/<key>.")
    return parsed.netloc, key


def join(base, *parts):
    """Join parts to a location, and keep its scheme."""
    if is_local(base):
        return os.path.join(local_path(base), *parts)
    return "/".join([str(base).rstrip("/")] + [p.strip("/") for p in parts])


def check_allowed(uri):
    """Refuse a local location when STG_REQUIRE_OBJECT_STORAGE=1."""
    if is_local(uri) and os.environ.get("STG_REQUIRE_OBJECT_STORAGE") == "1":
        raise StorageError(
            f"{uri!r} is local storage, and STG_REQUIRE_OBJECT_STORAGE=1 allows only "
            "object storage (s3://). Use local storage only for demos and proofs of concept.")


# ---- credentials -----------------------------------------------------------

def env_secret(name, env=None):
    """Read a secret from NAME, or from the file that NAME_FILE names."""
    env = os.environ if env is None else env
    value = env.get(name)
    if value:
        return value
    path = env.get(f"{name}_FILE")
    if path:
        with open(path) as handle:
            return handle.read().strip()
    return None


def s3_client():
    """A boto3 S3 client. boto3 is in the "storage" extra and in all images."""
    import boto3

    kwargs = {}
    endpoint = os.environ.get("AWS_ENDPOINT_URL_S3") or os.environ.get("AWS_ENDPOINT_URL")
    if endpoint:
        kwargs["endpoint_url"] = endpoint
    key_id = env_secret("AWS_ACCESS_KEY_ID")
    secret = env_secret("AWS_SECRET_ACCESS_KEY")
    if key_id and secret:
        kwargs["aws_access_key_id"] = key_id
        kwargs["aws_secret_access_key"] = secret
    return boto3.client("s3", **kwargs)


def _missing(error):
    code = getattr(error, "response", {}).get("Error", {}).get("Code", "")
    return code in ("404", "NoSuchKey", "NotFound")


# ---- bytes and text --------------------------------------------------------

def exists(uri):
    if is_local(uri):
        return os.path.exists(local_path(uri))
    bucket, key = split_s3(uri)
    try:
        s3_client().head_object(Bucket=bucket, Key=key)
        return True
    except Exception as error:  # botocore.exceptions.ClientError
        if _missing(error):
            return False
        raise


def read_bytes(uri):
    if is_local(uri):
        with open(local_path(uri), "rb") as handle:
            return handle.read()
    bucket, key = split_s3(uri)
    try:
        return s3_client().get_object(Bucket=bucket, Key=key)["Body"].read()
    except Exception as error:
        if _missing(error):
            raise FileNotFoundError(f"{uri} does not exist") from error
        raise


def write_bytes(uri, data):
    """Write data once. Raise StorageError if the location exists."""
    if is_local(uri):
        path = local_path(uri)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        try:
            with open(path, "xb") as handle:
                handle.write(data)
        except FileExistsError as error:
            raise StorageError(f"{uri} already exists. A run never overwrites a file.") from error
        return
    bucket, key = split_s3(uri)
    client = s3_client()
    try:
        # IfNoneMatch="*" makes the write fail when the key exists (S3 conditional write).
        client.put_object(Bucket=bucket, Key=key, Body=data, IfNoneMatch="*")
    except Exception as error:
        code = getattr(error, "response", {}).get("Error", {}).get("Code", "")
        if code in ("PreconditionFailed", "ConditionalRequestConflict", "412"):
            raise StorageError(f"{uri} already exists. A run never overwrites a file.") from error
        raise


def read_text(uri):
    return read_bytes(uri).decode("utf-8")


def write_text(uri, text):
    write_bytes(uri, text.encode("utf-8"))


# ---- tables ----------------------------------------------------------------

def read_csv(uri, **kwargs):
    import pandas as pd

    return pd.read_csv(io.BytesIO(read_bytes(uri)), **kwargs)


def write_csv(df, uri, index=False, **kwargs):
    buffer = io.StringIO()
    df.to_csv(buffer, index=index, **kwargs)
    write_text(uri, buffer.getvalue())
