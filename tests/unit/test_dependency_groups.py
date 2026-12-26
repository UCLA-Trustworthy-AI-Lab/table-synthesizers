"""Each model belongs to one dependency group, and each group declares its libraries.

tests/model_map.py has MODEL_GROUP (model -> group). setup.cfg declares the
libraries: the "core" group is install_requires, every other group is an
extra with the same name. These tests keep the two files in step, and scan
each model folder so an import that no group declares fails here first.
"""

import ast
import configparser
import importlib.util
import os
import re
import sys
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "stg"

_spec = importlib.util.spec_from_file_location("model_map", ROOT / "tests" / "model_map.py")
model_map = importlib.util.module_from_spec(_spec)
sys.modules["model_map"] = model_map
_spec.loader.exec_module(model_map)

# Not in a group yet: its code is not on main (PR #19).
UNGROUPED = {"LTM_VAE"}

# Import name -> distribution name, where the two differ.
DIST = {
    "sklearn": "scikit-learn",
    "imblearn": "imbalanced-learn",
    "snsynth": "smartnoise-synth",
    "PIL": "pillow",
    "be_great": "be-great",
    "tabpfn_extensions": "tabpfn-extensions",
    "category_encoders": "category-encoders",
    "tomli_w": "tomli-w",
}

# Imports that need no declaration, with the reason.
NOT_REQUIRED = {
    "__main__": "the interpreter's own module",
    "nirvana_dl": "optional, only on Yandex Nirvana; imported inside try",
    "zero": "optional libzero; stg.zero_workaround replaces it",
    "wandb": "optional logger; TabDiff loads it lazily and falls back to a null logger",
}

# Folders that the wrapper does not run, with the reason.
NOT_RUN = {
    "TabDiff/TabDiff_repo/eval": "upstream evaluation scripts; the wrapper passes --no_eval",
}


def _norm(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def _config():
    cfg = configparser.ConfigParser()
    cfg.read(ROOT / "setup.cfg")
    return cfg


def _names(block):
    """Distribution names in a setup.cfg requirement list."""
    out = set()
    for line in block.splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            out.add(_norm(re.split(r"[<>=!~;\[ ]", line, maxsplit=1)[0]))
    return out


def declared(group):
    """Distributions that a model in this group can import."""
    cfg = _config()
    names = _names(cfg["options"]["install_requires"])
    if group != "core":
        names |= _names(cfg["options.extras_require"][group])
    return names


def model_dir(model):
    return SRC / ("identity" if model == "Identity" else model)


def third_party_imports(folder):
    """{distribution: first file} for every import in this folder (any depth)."""
    local = {p.stem for p in folder.rglob("*") if p.suffix == ".py" or p.is_dir()}
    skip = {str(folder.parent / rel) for rel in NOT_RUN}
    found = {}
    for path in sorted(folder.rglob("*.py")):
        if any(str(path).startswith(s + os.sep) for s in skip):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)   # old escapes in vendored code
            tree = ast.parse(path.read_text(errors="ignore"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                tops = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                tops = [node.module.split(".")[0]]
            else:
                continue
            for top in tops:
                if (top in sys.stdlib_module_names or top in local or top in ("stg", "src")
                        or top in NOT_REQUIRED):
                    continue
                found.setdefault(_norm(DIST.get(top, top)), str(path.relative_to(SRC)))
    return found


def test_every_model_has_one_known_group():
    assert set(model_map.MODEL_GROUP) == set(model_map.MODELS) - UNGROUPED
    assert set(model_map.MODEL_GROUP.values()) <= set(model_map.GROUPS)


def test_every_group_except_core_is_an_extra():
    extras = set(_config()["options.extras_require"])
    assert set(model_map.GROUPS) - {"core"} <= extras


def test_all_extra_has_every_group_that_shares_the_core_python():
    """synthcity needs its own Python (docker/Dockerfile.synthcity), so "all" leaves it out."""
    cfg = _config()["options.extras_require"]
    expected = set()
    for group in model_map.GROUPS:
        if group not in ("core", "synthcity"):
            expected |= _names(cfg[group])
    assert _names(cfg["all"]) == expected


def test_groups_for():
    assert model_map.groups_for(["AIM", "CTGAN", "TVAE"]) == ["core", "aim"]
    assert model_map.groups_for([]) == []
    with pytest.raises(ValueError, match="LTM_VAE"):
        model_map.groups_for(["LTM_VAE"])


@pytest.mark.parametrize("model", sorted(set(model_map.MODELS) - UNGROUPED))
def test_model_imports_are_declared(model):
    """The parameter is the model name, so CI's --models selects this test with the model."""
    group = model_map.MODEL_GROUP[model]
    names = declared(group)
    missing = {dist: f for dist, f in third_party_imports(model_dir(model)).items() if dist not in names}
    assert not missing, (
        f"{model} (group {group!r}) imports libraries that setup.cfg does not declare "
        f"for that group: {missing}"
    )


# The extras that each image installs. The unit and integration stages run
# in the base image, and the GPU stage runs in the gpu image (#44).
IMAGE_EXTRAS = [("base", "llm"), ("gpu", "llm"), ("base", "tabpfn"), ("gpu", "tabpfn")]


@pytest.mark.skipif(not (ROOT / "docker").is_dir(), reason="the images do not contain docker/")
@pytest.mark.parametrize("image, extra", IMAGE_EXTRAS)
def test_image_installs_the_extra_with_pinned_versions(image, extra):
    dockerfile = (ROOT / "docker" / f"Dockerfile.{image}").read_text()
    match = re.search(r'uv pip install[^\n]*-e "\.\[([a-z,]+)\]"', dockerfile)
    assert match and extra in match.group(1).split(","), (
        f"Dockerfile.{image} must install the {extra} extra, so CI tests its models (#44)"
    )
    pins = (ROOT / "docker" / "constraints" / f"{image}.txt").read_text().splitlines()
    pinned = {line.split("==")[0] for line in pins if "==" in line}
    for name in sorted(_names(_config()["options.extras_require"][extra])):
        assert name in pinned, f"docker/constraints/{image}.txt has no pin for {name}"


# TabPFNUnsupervised selects the weights with ModelVersion and
# create_default_for_version (#44). tabpfn 6.0.0 is the first release with
# this API, and tabpfn-extensions 0.2.1 is the first release that accepts it.
API_FLOORS = {"tabpfn": "6.0.0", "tabpfn-extensions": "0.2.1"}


@pytest.mark.parametrize("extra", ["tabpfn", "all"])
@pytest.mark.parametrize("name", sorted(API_FLOORS))
def test_tabpfn_minimum_has_the_model_version_api(extra, name):
    from packaging.requirements import Requirement
    from packaging.version import Version

    block = _config()["options.extras_require"][extra]
    reqs = [
        Requirement(line.split("#", 1)[0].strip())
        for line in block.splitlines()
        if line.split("#", 1)[0].strip()
    ]
    (req,) = [r for r in reqs if _norm(r.name) == name]
    floors = [Version(s.version) for s in req.specifier if s.operator == ">="]
    assert floors and min(floors) >= Version(API_FLOORS[name]), (
        f"setup.cfg [{extra}] allows {req}, but the code needs {name}>={API_FLOORS[name]}"
    )


def _numpy_specs(block):
    from packaging.requirements import Requirement

    lines = [line.split("#", 1)[0].strip() for line in block.splitlines()]
    return [r.specifier for r in map(Requirement, filter(None, lines)) if _norm(r.name) == "numpy"]


def test_only_synthcity_keeps_numpy_below_2():
    """The core had numpy<2 for every model, but only synthcity needs it (#50)."""
    cfg = _config()
    (core,) = _numpy_specs(cfg["options"]["install_requires"])
    assert core.contains("1.26.4") and core.contains("2.4.6")
    for extra, block in cfg["options.extras_require"].items():
        limited = any(not spec.contains("2.4.6") for spec in _numpy_specs(block))
        assert limited == (extra == "synthcity"), f"[{extra}] numpy<2: {limited}"


@pytest.mark.skipif(not (ROOT / "docker").is_dir(), reason="the images do not contain docker/")
@pytest.mark.parametrize("image, major", [("base", "2"), ("gpu", "2"), ("synthcity", "1")])
def test_image_has_the_numpy_that_its_models_support(image, major):
    """CI must run NumPy 2, or nothing tests that the models work with it (#50)."""
    pins = (ROOT / "docker" / "constraints" / f"{image}.txt").read_text()
    assert re.search(r"^numpy==(\d+)\.", pins, re.M).group(1) == major


@pytest.mark.skipif(not (ROOT / "docker").is_dir(), reason="the images do not contain docker/")
def test_synthcity_image_limits_numpy_without_the_pins():
    """refresh-pins.yaml builds without the package pins, so the Dockerfile itself must have the limit."""
    text = re.sub(r"\\\n", " ", (ROOT / "docker" / "Dockerfile.synthcity").read_text())
    installs = [line for line in re.split(r"\n|&&", text)
                if "uv pip install" in line and ("requirements.txt" in line or "pgmpy" in line)
                and not line.lstrip().startswith("#")]
    assert len(installs) == 2
    assert all('"numpy<2"' in line for line in installs)
