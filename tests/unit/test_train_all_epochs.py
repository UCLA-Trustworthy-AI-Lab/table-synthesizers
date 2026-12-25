"""train_all_compatible_models.py --epochs sets each phase of AutoDiff (#89)."""

import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.repo  # the images do not contain the training script

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def test_epochs_option_sets_both_autodiff_phases():
    from train_all_compatible_models import get_model_config
    config = get_model_config("AutoDiff", override_epochs=7)
    assert (config["n_epochs"], config["diff_n_epochs"]) == (7, 7)
