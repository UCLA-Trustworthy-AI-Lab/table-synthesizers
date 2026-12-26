#!/usr/bin/env python3
"""Environment check for table-synthesizers (the ``stg`` package).

Answers "can this environment run stg?" before any test or training run:
declared dependency versions, imports that only fail at runtime (e.g. pyarrow 26
with numpy < 2), parquet I/O, the torch device (CUDA kernel compatibility,
float64 support on the GPU), which synthesizers are available, and a tiny
fit/sample smoke test.

Standard library only. Every probe runs in a fresh child interpreter, so a broken
import or a hard crash (segfault, abort) is reported as a FAIL instead of
killing the checker.

Usage:
    python scripts/env_check.py [--json out.json] [--strict] [--expect-cuda]
                                [--expect-models Identity,CTGAN] [--timeout 300]
                                [-v | -vv | --debug]

    -v        print each probe with its timing, and the full traceback of any
              probe that fails (the table keeps a one-line summary)
    -vv/--debug  also print every probe's source and full output, the
              interpreter/paths/GPU environment variables, and run probes with
              PYTHONFAULTHANDLER=1 (Python stack on segfault/abort) and
              CUDA_LAUNCH_BLOCKING=1 (CUDA errors at the failing call)
Verbose output goes to stderr, so stdout stays the result table.

Exit code: 0 if nothing FAILed (with --strict, nothing WARNed either), else 1.
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time

PASS, WARN, FAIL, INFO = "PASS", "WARN", "FAIL", "INFO"

# (import name, required). Optional modules only WARN when missing: the
# framework degrades gracefully without them.
MODULES = [
    ("numpy", True),
    ("pandas", True),
    ("pyarrow", True),
    ("scipy", True),
    ("sklearn", True),
    ("torch", True),
    ("sdv", True),
    ("stg", True),
    ("synthcity", False),
    ("transformers", False),
]


VERBOSITY = 0  # 0 quiet, 1 verbose (-v), 2 debug (-vv / --debug)
PROBE_LOG = []  # per-probe details, written to --json when verbose

# Debug mode must never change outcomes. Not TORCH_SHOW_CPP_STACKTRACES: with
# torch 2.2.2 on macOS x86 it segfaults on any raised torch exception.
DEBUG_ENV = {"PYTHONFAULTHANDLER": "1", "CUDA_LAUNCH_BLOCKING": "1"}
DEBUG_SHOWN_VARS = ["PYTHONPATH", "VIRTUAL_ENV", "PATH", "LD_LIBRARY_PATH",
                    "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES",
                    "NVIDIA_DRIVER_CAPABILITIES", "CUDA_HOME", "OMP_NUM_THREADS"]


def _say(message):
    print(message, file=sys.stderr, flush=True)


def _indent(text, prefix="    | "):
    return "\n".join(prefix + line for line in str(text).rstrip().splitlines())


def _text(stream):
    # TimeoutExpired may carry bytes even when text=True was requested.
    if isinstance(stream, bytes):
        return stream.decode(errors="replace")
    return stream or ""


def _summarize(returncode, stdout, stderr):
    """(value, error) from a finished probe's exit code and output."""
    lines = [line for line in stdout.splitlines() if line.strip()]
    if returncode != 0 or not lines:
        err = stderr.strip().splitlines()
        fatal = [line for line in err if line.startswith("Fatal Python error")]
        tail = fatal[0] if fatal else err[-1] if err else f"exit code {returncode}"
        if returncode < 0:
            tail = f"killed by signal {-returncode}: {tail}"
        return None, tail
    try:
        return json.loads(lines[-1]), None
    except json.JSONDecodeError:
        return None, f"unparseable probe output: {lines[-1][:200]}"


def probe(code, timeout=300, label=None):
    """Run ``code`` in a fresh interpreter; it must print one JSON value as its
    last stdout line. Returns (value, None) on success or (None, error)."""
    label = label or code.strip().splitlines()[0][:60]
    env = dict(os.environ, **DEBUG_ENV) if VERBOSITY >= 2 else None
    if VERBOSITY >= 2:
        _say(f"[probe] {label}\n{_indent(code, '    > ')}")
    start = time.monotonic()
    try:
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True,
                              text=True, timeout=timeout, env=env)
        returncode, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
        value, err = _summarize(returncode, stdout, stderr)
    except subprocess.TimeoutExpired as exc:
        returncode, stdout, stderr = None, _text(exc.stdout), _text(exc.stderr)
        value, err = None, f"timed out after {timeout}s"
    seconds = time.monotonic() - start

    if VERBOSITY >= 1:
        PROBE_LOG.append({"label": label, "exit_code": returncode, "seconds": round(seconds, 2),
                          "error": err, "stdout": stdout, "stderr": stderr})
        # "error", not FAILED: the check decides PASS/WARN/FAIL (an optional
        # module that fails to import is only a WARN).
        _say(f"[probe] {label}: {'ok' if err is None else 'error'} in {seconds:.1f}s"
             f" (exit {returncode})")
        if VERBOSITY >= 2 and stdout.strip():
            _say(f"  stdout:\n{_indent(stdout)}")
        if stderr.strip() and (err is not None or VERBOSITY >= 2):
            _say(f"  stderr:\n{_indent(stderr)}")
    return value, err


def debug_header():
    lines = [f"[debug] interpreter: {sys.executable}",
             f"[debug] python:      {sys.version.splitlines()[0]}",
             f"[debug] platform:    {platform.platform()}",
             f"[debug] cwd:         {os.getcwd()}",
             f"[debug] probes run with: {' '.join(f'{k}={v}' for k, v in DEBUG_ENV.items())}"]
    lines += [f"[debug] env {name}={os.environ[name]}" for name in DEBUG_SHOWN_VARS
              if name in os.environ]
    return "\n".join(lines)


def check_python():
    ok = sys.version_info >= (3, 10)
    return [("python", PASS if ok else FAIL,
             f"{platform.python_version()} ({platform.machine()}, {platform.system()})"
             + ("" if ok else " - stg requires >= 3.10"))]


def check_imports(modules=MODULES, timeout=300):
    results = []
    for name, required in modules:
        value, err = probe(
            f"import json, {name} as m; print(json.dumps(getattr(m, '__version__', '?')))",
            timeout, label=f"import {name}",
        )
        if err is None:
            results.append((f"import {name}", PASS, str(value)))
        else:
            results.append((f"import {name}", FAIL if required else WARN,
                            err if required else f"optional, not usable: {err}"))
    return results


_REQUIREMENTS_PROBE = r"""
import json
from importlib.metadata import requires, version, PackageNotFoundError
from packaging.requirements import Requirement
try:
    declared = requires('table-synthesizers') or []
except PackageNotFoundError:
    # Not pip-installed (e.g. run from a checkout with PYTHONPATH=src):
    # read install_requires from setup.cfg instead.
    import configparser
    cfg = configparser.ConfigParser()
    if not cfg.read('setup.cfg'):
        raise
    declared = [l.strip() for l in cfg['options']['install_requires'].splitlines() if l.strip()]
rows = []
for raw in declared:
    req = Requirement(raw)
    if req.marker and not req.marker.evaluate({'extra': ''}):
        continue  # belongs to an extra such as [dev]
    try:
        installed = version(req.name)
    except PackageNotFoundError:
        rows.append([req.name, str(req.specifier), None, False])
        continue
    rows.append([req.name, str(req.specifier), installed,
                 req.specifier.contains(installed, prereleases=True)])
print(json.dumps(rows))
"""


def check_declared_requirements(timeout=300):
    rows, err = probe(_REQUIREMENTS_PROBE, timeout, label="declared requirements")
    if err is not None:
        return [("declared requirements", WARN, f"could not evaluate: {err}")]
    results = []
    for name, spec, installed, ok in rows:
        if installed is None:
            results.append((f"requires {name}{spec}", FAIL, "not installed"))
        else:
            results.append((f"requires {name}{spec}", PASS if ok else FAIL,
                            installed if ok else f"{installed} does not satisfy {spec}"))
    return results


# Read back by path with pyarrow's own file system, not through a Python file
# object. If a pyarrow worker thread holds the last reference to a Python file
# wrapper (BytesIO, or the handle pandas opens), it can release it after the
# interpreter starts to shut down. CPython then exits that thread and
# libstdc++ aborts ("terminate called without an active exception", signal 6).
# On a DGX Spark this hit about 6% of BytesIO round trips, after the output
# was already printed. The multithreaded reader stays under test.
_PARQUET_PROBE = r"""
import json, os, tempfile
import pandas as pd
import pyarrow.parquet as pq
df = pd.DataFrame({'a': [1, 2], 'b': ['x', 'y']})
with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, 'probe.parquet')
    df.to_parquet(path, engine='pyarrow', index=False)
    back = pq.read_table(path).to_pandas()
assert back.equals(df), back
print(json.dumps('round trip ok'))
"""


def check_parquet(timeout=300):
    value, err = probe(_PARQUET_PROBE, timeout, label="parquet round trip")
    return [("parquet (pyarrow)", PASS if err is None else FAIL, value if err is None else err)]


_TORCH_PROBE = r"""
import json, torch
info = {'version': torch.__version__, 'built_cuda': torch.version.cuda}
a = torch.rand(64, 64); info['cpu_matmul'] = bool(torch.isfinite(a @ a).all())

def try_device(dev):
    out = {}
    try:
        x = torch.rand(64, 64, device=dev); out['matmul'] = bool(torch.isfinite(x @ x).all())
    except Exception as e:
        out['matmul'] = False; out['matmul_error'] = str(e).splitlines()[0][:200]
    try:
        torch.zeros(4, dtype=torch.float64, device=dev) + 1; out['float64'] = True
    except Exception as e:
        out['float64'] = False; out['float64_error'] = str(e).splitlines()[0][:200]
    return out

info['cuda'] = torch.cuda.is_available()
if info['cuda']:
    p = torch.cuda.get_device_properties(0)
    info.update(name=torch.cuda.get_device_name(0), capability=[p.major, p.minor],
                memory_gib=round(p.total_memory / 2**30, 1),
                arch_list=torch.cuda.get_arch_list(), cuda_device=try_device('cuda'))
mps = getattr(torch.backends, 'mps', None)
info['mps'] = bool(mps and mps.is_available())
if info['mps']:
    info['mps_device'] = try_device('mps')
print(json.dumps(info))
"""


def _arch_support(capability, arch_list):
    """How torch's compiled kernels cover a GPU of this compute capability."""
    major, minor = capability
    sm = [a for a in arch_list if a.startswith("sm_")]
    ptx = [a for a in arch_list if a.startswith("compute_")]
    # Same-major cubins run on equal or newer minors (e.g. sm_120 on SM 12.1).
    if any(int(a[3:]) // 10 == major and int(a[3:]) % 10 <= minor for a in sm):
        return PASS, "native kernels"
    if any(int(a[8:]) <= major * 10 + minor for a in ptx):
        return WARN, "PTX JIT only (slow first run)"
    return FAIL, "no kernels for this GPU"


def check_torch(expect_cuda=False, timeout=300):
    info, err = probe(_TORCH_PROBE, timeout, label="torch device")
    if err is not None:
        return [("torch device", FAIL, err)]
    results = [("torch", PASS, f"{info['version']} (built for CUDA {info['built_cuda']})"),
               ("cpu compute", PASS if info["cpu_matmul"] else FAIL, "matmul")]
    if info["cuda"]:
        cap = info["capability"]
        dev = info["cuda_device"]
        status, why = _arch_support(cap, info["arch_list"])
        results.append(("cuda device", INFO,
                        f"{info['name']} SM {cap[0]}.{cap[1]}, {info['memory_gib']} GiB"))
        results.append(("cuda kernels", status if dev["matmul"] else FAIL,
                        f"{why}; arch list {info['arch_list']}"
                        + ("" if dev["matmul"] else f"; {dev.get('matmul_error')}")))
        results.append(("cuda float64", PASS if dev["float64"] else WARN,
                        "supported" if dev["float64"] else dev.get("float64_error")))
    elif expect_cuda:
        results.append(("cuda device", FAIL,
                        f"--expect-cuda given but torch sees no CUDA device "
                        f"(torch built for CUDA {info['built_cuda']})"))
    if info["mps"]:
        dev = info["mps_device"]
        results.append(("mps compute", PASS if dev["matmul"] else FAIL,
                        "matmul" if dev["matmul"] else dev.get("matmul_error")))
        results.append(("mps float64", PASS if dev["float64"] else WARN,
                        "supported" if dev["float64"] else
                        "unsupported: models that use float64 tensors fail on MPS"))
    if not info["cuda"] and not info["mps"]:
        results.append(("accelerator", INFO, "none; models run on CPU"))
    return results


_REGISTRY_PROBE = r"""
import json
import stg.tableSynthesizer as ts
flags = {k[:-len('_AVAILABLE')]: bool(v) for k, v in vars(ts).items()
         if k.endswith('_AVAILABLE') and isinstance(v, bool)}
print(json.dumps({'models': sorted(ts.DEFAULT_MODELS), 'flags': flags}))
"""


def check_registry(expect_models=(), timeout=300):
    info, err = probe(_REGISTRY_PROBE, timeout, label="model registry")
    if err is not None:
        return [("model registry", FAIL, err)]
    models = info["models"]
    unavailable = sorted(k for k, ok in info["flags"].items() if not ok)
    results = [("models available", PASS, f"{len(models)}: {', '.join(models)}")]
    if unavailable:
        results.append(("models unavailable", WARN,
                        f"{', '.join(unavailable)} (missing optional dependencies)"))
    missing = [m for m in expect_models if m not in models]
    if missing:
        results.append(("expected models", FAIL, f"missing: {', '.join(missing)}"))
    return results


_SMOKE_PROBE = r"""
import json
import numpy as np, pandas as pd
from stg.identity.identity import Identity
df = pd.DataFrame({'cat': ['a', 'b', 'a', 'c'], 'num': np.arange(4, dtype=float)})
m = Identity(enable_data_manager=False, enable_config_manager=False)
m.fit(df)
out = m.sample(len(df), return_dataframe=True)
assert len(out) == len(df), out
assert set(out.columns) == set(df.columns), list(out.columns)
print(json.dumps('Identity fit/sample ok'))
"""


def check_smoke(timeout=300):
    value, err = probe(_SMOKE_PROBE, timeout, label="stg smoke")
    return [("stg smoke", PASS if err is None else FAIL, value if err is None else err)]


def exit_code(results, strict=False):
    failing = {FAIL, WARN} if strict else {FAIL}
    return 1 if any(status in failing for _, status, _ in results) else 0


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", help="also write results to this JSON file")
    parser.add_argument("--strict", action="store_true", help="treat WARN as failure")
    parser.add_argument("--expect-cuda", action="store_true",
                        help="FAIL if torch cannot see a CUDA device")
    parser.add_argument("--expect-models", default="",
                        help="comma-separated model names that must be available")
    parser.add_argument("--timeout", type=int, default=300, help="seconds per probe")
    parser.add_argument("-v", "--verbose", action="count", default=0,
                        help="-v: probe timings and full tracebacks on failure; "
                             "-vv: debug (probe source, all output, environment)")
    parser.add_argument("--debug", dest="verbose", action="store_const", const=2,
                        help="same as -vv")
    return parser


def main(argv=None):
    global VERBOSITY
    args = build_parser().parse_args(argv)
    VERBOSITY = args.verbose
    if VERBOSITY >= 2:
        _say(debug_header())
    expect_models = [m.strip() for m in args.expect_models.split(",") if m.strip()]

    results = []
    results += check_python()
    results += check_imports(timeout=args.timeout)
    results += check_declared_requirements(args.timeout)
    results += check_parquet(args.timeout)
    results += check_torch(args.expect_cuda, args.timeout)
    results += check_registry(expect_models, args.timeout)
    results += check_smoke(args.timeout)

    width = max(len(name) for name, _, _ in results)
    for name, status, detail in results:
        print(f"{status:<4}  {name:<{width}}  {detail}")
    counts = {s: sum(1 for _, st, _ in results if st == s) for s in (PASS, WARN, FAIL, INFO)}
    code = exit_code(results, args.strict)
    print(f"\n{counts[PASS]} passed, {counts[WARN]} warnings, {counts[FAIL]} failed"
          f" -> {'OK' if code == 0 else 'NOT OK'}")

    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"platform": {"machine": platform.machine(), "system": platform.system(),
                                    "python": platform.python_version()},
                       "results": [{"check": n, "status": s, "detail": d} for n, s, d in results],
                       "counts": counts, "exit_code": code,
                       **({"probes": PROBE_LOG} if VERBOSITY >= 1 else {})}, fh, indent=2)
    return code


if __name__ == "__main__":
    sys.exit(main())
