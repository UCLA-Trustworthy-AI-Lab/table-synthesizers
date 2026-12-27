"""Show the log messages of a run on stderr. The runs call it; an import of stg changes nothing.

    STG_LOG_LEVEL    DEBUG, INFO (default), WARNING, ERROR or CRITICAL
    STG_LOG_FORMAT   text (default), or json: one JSON object for each message

The values of secret environment variables, and of the files that ``*_FILE`` names, are
masked. A secret shorter than 8 characters is not masked, because it would match normal text.
"""

import json
import logging
import os
import re
import sys
import time
from pathlib import Path

LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
FORMATS = ("text", "json")
SECRET_KEY = re.compile(r"(api[_-]?key|secret|password|token|access[_-]?key)", re.IGNORECASE)
_MIN_SECRET = 8


def _secrets(env):
    found = set()
    for name, value in env.items():
        if not value or not SECRET_KEY.search(name):
            continue
        if name.upper().endswith("_FILE"):
            try:
                value = Path(value).read_text()
            except (OSError, UnicodeDecodeError):
                continue
        value = value.strip()
        if len(value) >= _MIN_SECRET:
            found.add(value)
    return sorted(found, key=len, reverse=True)   # a secret can be a part of a longer one


class _Formatter(logging.Formatter):
    converter = time.gmtime

    def __init__(self, fmt, secrets):
        super().__init__("%(asctime)sZ %(levelname)s %(name)s: %(message)s", "%Y-%m-%dT%H:%M:%S")
        self._json, self._secrets = fmt == "json", secrets

    def _mask(self, text):
        for secret in self._secrets:
            text = text.replace(secret, "***")
        return text

    def format(self, record):
        if not self._json:
            return self._mask(super().format(record))
        # Mask before the JSON encoding, which changes the quotes in a secret.
        out = {"time": self.formatTime(record, self.datefmt) + "Z", "level": record.levelname,
               "logger": record.name, "message": self._mask(record.getMessage())}
        if record.exc_info:
            out["exception"] = self._mask(self.formatException(record.exc_info))
        return json.dumps(out)


class _Handler(logging.StreamHandler):
    """Our handler, so that a second setup() replaces it. With no stream, it follows sys.stderr."""

    def __init__(self, stream=None):
        super().__init__(stream)
        self._fixed = stream

    def emit(self, record):
        self.stream = self._fixed or sys.stderr
        super().emit(record)


def setup(env=None, stream=None):
    """Send the messages of stg, and of synthcity if it is loaded, to `stream` (default: stderr)."""
    env = os.environ if env is None else env
    level = (env.get("STG_LOG_LEVEL") or "INFO").upper()
    fmt = (env.get("STG_LOG_FORMAT") or "text").lower()
    if level not in LEVELS:
        raise ValueError(f"STG_LOG_LEVEL must be one of: {', '.join(LEVELS)}. It is {level!r}.")
    if fmt not in FORMATS:
        raise ValueError(f"STG_LOG_FORMAT must be one of: {', '.join(FORMATS)}. It is {fmt!r}.")
    handler = _Handler(stream)
    handler.setFormatter(_Formatter(fmt, _secrets(env)))
    logger = logging.getLogger("stg")
    for old in [h for h in logger.handlers if isinstance(h, _Handler)]:
        logger.removeHandler(old)
    logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False   # a library calls basicConfig(), and its handler would repeat each line
    if "synthcity" in sys.modules:   # it logs with loguru, and shows only CRITICAL
        import loguru

        loguru.logger.remove()
        # diagnose=False: loguru would add the values of the variables, which can be data rows.
        loguru.logger.add(handler, level=level, format="{message}", diagnose=False)
