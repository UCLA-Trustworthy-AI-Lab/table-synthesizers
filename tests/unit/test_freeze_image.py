"""Tests for scripts/freeze_image.py (the version pins of each image)."""

import importlib.util
import os
import sys
from pathlib import Path

import pytest

# The images do not hold scripts/, so leave this module out of a run in an image.
pytestmark = pytest.mark.repo
if not Path(__file__).resolve().parents[2].joinpath("scripts").is_dir():
    pytest.skip("needs scripts/ from the repo checkout", allow_module_level=True)

_SCRIPT = os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "freeze_image.py")
_spec = importlib.util.spec_from_file_location("freeze_image", _SCRIPT)
freeze_image = importlib.util.module_from_spec(_spec)
sys.modules["freeze_image"] = freeze_image
_spec.loader.exec_module(freeze_image)


def test_pins_use_exact_versions_and_normalized_names():
    pins = freeze_image.pins_from_dist_info(["be_great-0.0.14", "PyYAML-6.0.2", "numpy-1.26.4"])
    assert pins == ["be-great==0.0.14", "numpy==1.26.4", "pyyaml==6.0.2"]


def test_pins_leave_out_the_torch_family_and_stg():
    names = [
        "torch-2.14.1+cu130",
        "torchvision-0.29.1+cu130",
        "torchaudio-2.11.1+cpu",
        "nvidia_cublas-13.1.1.3",
        "triton-3.6.0",
        "stg-0.0.1",
        "table_synthesizers-0.1.0",
        "pandas-2.3.3",
    ]
    assert freeze_image.pins_from_dist_info(names) == ["pandas==2.3.3"]


def test_pins_drop_local_version_labels():
    assert freeze_image.pins_from_dist_info(["jaxlib-0.4.30+cuda12"]) == ["jaxlib==0.4.30"]


def test_dist_info_names_from_a_tar_listing():
    listing = [
        "usr/local/lib/python3.11/site-packages/",
        "usr/local/lib/python3.11/site-packages/numpy-1.26.4.dist-info/",
        "usr/local/lib/python3.11/site-packages/numpy-1.26.4.dist-info/METADATA",
        "opt/venv/lib/python3.11/site-packages/be_great-0.0.14.dist-info/",
        "usr/lib/python3/dist-packages/apt-2.4.dist-info/",
    ]
    assert freeze_image.dist_info_names(listing) == ["be_great-0.0.14", "numpy-1.26.4"]


def test_pins_leave_out_the_installer_tools():
    # The torch index has only some setuptools versions, and it replaces PyPI
    # in the torch install step. A setuptools pin there has no solution.
    names = ["setuptools-84.2.1", "pip-26.3.1", "wheel-0.46.3", "scipy-1.15.3"]
    assert freeze_image.pins_from_dist_info(names) == ["scipy==1.15.3"]
