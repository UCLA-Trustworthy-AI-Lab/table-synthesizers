"""#60 step 3: training metrics for PATECTGAN, TabDDPM and AutoDiff.

Each model sends its rows to an attached Recorder. A recorder must not change
the training: with the same seed, the samples are the same with and without it.
"""
import random

import numpy as np
import pytest
import torch

from stg.run_metrics import Recorder
from stg.PATECTGAN.patectgan import PATECTGAN
from stg.TabDDPM.tabddpm import TabDDPM
from stg.AutoDiff.autodiff_synthesizer import AutoDiffSynthesizer, AUTODIFF_AVAILABLE

pytestmark = pytest.mark.gpu


def _seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _steps(rec):
    return [r for r in rec.train if "step" in r]


def _patectgan():
    return PATECTGAN(epochs=3, batch_size=10, verbose=False, warm_start_steps=2, cuda=False,
                     seed=0)  # without a seed, the privacy noise ignores the global seed


def _tabddpm():
    return TabDDPM(steps=4, num_timesteps=10, lr=0.01, seed=0)


def _autodiff():
    return AutoDiffSynthesizer(n_epochs=3, diff_n_epochs=4, num_batches_per_epoch=2,
                               batch_size=10, seed=0)


def _fit_sample(make, data, recorder=None):
    _seed()
    model = make()
    if recorder is not None:
        model.set_recorder(recorder)
    model.fit(data)
    _seed(1)
    return model.sample(20, return_dataframe=True)


def test_patectgan_reports_one_row_for_each_iteration(sample_data):
    rec = Recorder()
    _fit_sample(_patectgan, sample_data, rec)
    steps = _steps(rec)
    assert [r["step"] for r in steps] == [1, 2, 3]
    for key in ("loss_g", "loss_s", "eps", "lr_g", "lr_s"):
        assert key in steps[0], key
    assert steps[0]["eps"] is not None
    assert rec.progress() == (3, 3 * 10)


def test_tabddpm_reports_each_step_with_the_lr_of_that_step(sample_data):
    rec = Recorder()
    _fit_sample(_tabddpm, sample_data, rec)
    steps = _steps(rec)
    assert [r["step"] for r in steps] == [1, 2, 3, 4]
    for key in ("loss", "loss_multi", "loss_gauss", "lr"):
        assert key in steps[0], key
    # _anneal_lr(s) runs after step s+1, so step k (k >= 2) used lr * (1 - (k - 2) / steps).
    assert steps[0]["lr"] == pytest.approx(0.01)
    assert steps[2]["lr"] == pytest.approx(0.01 * (1 - 1 / 4))


@pytest.mark.skipif(not AUTODIFF_AVAILABLE, reason="AutoDiff dependencies not installed")
def test_autodiff_reports_both_phases_with_unique_steps(sample_data):
    rec = Recorder()
    _fit_sample(_autodiff, sample_data, rec)
    steps = _steps(rec)
    assert [r["phase"] for r in steps] == ["autoencoder"] * 6 + ["diffusion"] * 8
    assert [r["step"] for r in steps] == list(range(1, 15))
    for row in steps:
        assert row["loss"] is not None and "lr" in row
    # OneCycleLR starts at max_lr / div_factor = 1e-2 / 25. A row that reads the lr
    # after lr_scheduler.step() shows the rate of the next step.
    lrs = [r["lr"] for r in steps[6:]]
    assert lrs[0] == pytest.approx(1e-2 / 25)
    # The schedule covers all the batches: the rate goes up to max_lr, and then down to almost 0 (#89).
    assert max(lrs) > 0.9 * 1e-2
    assert lrs[-1] < 1e-2 / 25


@pytest.mark.parametrize("make", [_patectgan, _tabddpm,
                                  pytest.param(_autodiff, marks=pytest.mark.skipif(
                                      not AUTODIFF_AVAILABLE, reason="AutoDiff not installed"))],
                         ids=["PATECTGAN", "TabDDPM", "AutoDiff"])
def test_recorder_does_not_change_the_samples(make, sample_data):
    plain = _fit_sample(make, sample_data)
    recorded = _fit_sample(make, sample_data, Recorder())
    assert plain.equals(recorded)


# --- Subprocess models: the rows come back through STG_CHILD_METRICS_FILE ---

def _epochs(rec, phase=None):
    return [r for r in rec.train if "epoch" in r and (phase is None or r.get("phase") == phase)]


def test_tabsyn_reports_the_epochs_of_both_subprocesses(sample_data):
    from stg.TabSyn.tabsyn_synthesizer import TabSynSynthesizer
    rec = Recorder()
    with TabSynSynthesizer(epochs=2, seed=0) as model:
        model.set_recorder(rec)
        model.fit(sample_data)
    vae, diffusion = _epochs(rec, "vae"), _epochs(rec, "diffusion")
    assert [r["epoch"] for r in vae] == [1, 2]
    assert [r["epoch"] for r in diffusion] == [1, 2]
    for key in ("loss", "loss_mse", "loss_ce", "loss_kl", "beta", "lr", "val_ce", "epoch_time_s"):
        assert key in vae[0], key
    for key in ("loss", "lr", "epoch_time_s"):
        assert key in diffusion[0], key
    # The rows keep the time of the child, so the diffusion rows come after the VAE rows.
    assert vae[0]["time"] < vae[1]["time"] < diffusion[0]["time"]


def test_tabdiff_reports_the_epochs_of_its_subprocess(sample_data):
    from stg.TabDiff.tabdiff_synthesizer import TabDiffSynthesizer
    rec = Recorder()
    with TabDiffSynthesizer(epochs=2, seed=0) as model:
        model.set_recorder(rec)
        model.fit(sample_data)
    epochs = _epochs(rec)
    assert [r["epoch"] for r in epochs] == [1, 2]
    for key in ("lr", "loss/total_loss", "loss/c_loss", "loss/d_loss", "closs_weight"):
        assert key in epochs[0], key
