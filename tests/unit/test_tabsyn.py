import gc
import os
import pytest
import pandas as pd
import numpy as np
import torch
from stg.TabSyn.tabsyn_synthesizer import TabSynSynthesizer, TABSYN_AVAILABLE

pytestmark = pytest.mark.gpu

@pytest.mark.skipif(not TABSYN_AVAILABLE, reason="TabSyn dependencies not installed")
def test_tabsyn_initialization():
    model = TabSynSynthesizer(epochs=1)
    assert model.epochs == 1

@pytest.mark.skipif(not TABSYN_AVAILABLE, reason="TabSyn dependencies not installed")
def test_tabsyn_fit_and_sample(sample_data):
    # Use epochs=1 to trigger fast path (mock training)
    model = TabSynSynthesizer(epochs=1)

    model.fit(sample_data)

    # Should use stored data bootstrap
    samples = model.sample(10, return_dataframe=True)

    assert len(samples) == 10
    assert samples.shape[1] == sample_data.shape[1]


# ------------------------------------------------------------------
# Cleanup lifecycle tests
# ------------------------------------------------------------------

@pytest.mark.skipif(not TABSYN_AVAILABLE, reason="TabSyn dependencies not installed")
def test_cleanup_callable_on_untrained_model():
    """cleanup() should be safe to call on a freshly-created (untrained) model."""
    model = TabSynSynthesizer(epochs=1)
    model.cleanup()  # should not raise
    assert model._cleaned_up is True
    assert model.trained is False


@pytest.mark.skipif(not TABSYN_AVAILABLE, reason="TabSyn dependencies not installed")
def test_cleanup_is_idempotent():
    """Calling cleanup() multiple times should not raise."""
    model = TabSynSynthesizer(epochs=1)
    model.cleanup()
    model.cleanup()  # second call should be a no-op
    assert model._cleaned_up is True


@pytest.mark.skipif(not TABSYN_AVAILABLE, reason="TabSyn dependencies not installed")
def test_context_manager_protocol(sample_data):
    """Using TabSynSynthesizer as a context manager should call cleanup on exit."""
    with TabSynSynthesizer(epochs=1) as synth:
        synth.fit(sample_data)
        assert synth.trained is True
        samples = synth.sample(5, return_dataframe=True)
        assert len(samples) == 5
    # After exiting the context manager, cleanup should have run
    assert synth._cleaned_up is True
    assert synth.trained is False


@pytest.mark.skipif(not TABSYN_AVAILABLE, reason="TabSyn dependencies not installed")
def test_sample_raises_after_cleanup(sample_data):
    """After cleanup(), sample() should raise RuntimeError."""
    model = TabSynSynthesizer(epochs=1)
    model.fit(sample_data)
    assert model.trained is True

    model.cleanup()
    assert model.trained is False

    with pytest.raises(RuntimeError, match="trained"):
        model.sample(10)


@pytest.mark.skipif(not TABSYN_AVAILABLE, reason="TabSyn dependencies not installed")
def test_cleanup_removes_the_run_folder():
    model = TabSynSynthesizer(epochs=1)
    folder = model._new_run_dir()
    model.cleanup()
    assert not os.path.exists(folder)
    assert model._cleaned_up is True


@pytest.mark.skipif(not TABSYN_AVAILABLE, reason="TabSyn dependencies not installed")
def test_the_run_folder_goes_with_the_model():
    model = TabSynSynthesizer(epochs=1)
    folder = model._new_run_dir()
    assert os.path.isdir(folder)
    del model
    gc.collect()
    assert not os.path.exists(folder)


# ------------------------------------------------------------------
# VAE loss with categorical columns (#87)
# ------------------------------------------------------------------

@pytest.mark.skipif(not TABSYN_AVAILABLE, reason="TabSyn dependencies not installed")
def test_vae_category_loss_is_the_mean_cross_entropy():
    from stg.TabSyn.tabsyn.vae.main import compute_loss

    logits = [torch.tensor([[2.0, 0.0], [0.0, 1.0]]), torch.tensor([[0.0, 1.0], [3.0, 0.0]])]
    labels = torch.tensor([[0, 1], [0, 0]])
    x = torch.zeros(2, 1)
    _, ce_loss, _, acc = compute_loss(x, labels, x, logits, torch.zeros(2, 3, 4), torch.zeros(2, 3, 4))

    expected = sum(torch.nn.functional.cross_entropy(l, labels[:, i]) for i, l in enumerate(logits)) / 2
    assert ce_loss.item() == pytest.approx(expected.item())
    assert acc.item() == pytest.approx(0.75)


@pytest.mark.skipif(not TABSYN_AVAILABLE, reason="TabSyn dependencies not installed")
def test_vae_number_loss_is_zero_without_numeric_columns():
    from stg.TabSyn.tabsyn.vae.main import compute_loss

    empty = torch.zeros(2, 0)
    mse_loss, _, _, _ = compute_loss(empty, torch.tensor([[0], [1]]), empty, [torch.zeros(2, 2)],
                                     torch.zeros(2, 3, 4), torch.zeros(2, 3, 4))
    assert mse_loss.item() == 0


# ------------------------------------------------------------------
# Copied rows
# ------------------------------------------------------------------

@pytest.mark.skipif(not TABSYN_AVAILABLE, reason="TabSyn dependencies not installed")
@pytest.mark.parametrize("epochs, columns", [(1, ["feature1", "target"]), (5, ["feature1"])])
def test_tabsyn_warns_that_the_rows_are_copies(sample_data, caplog, epochs, columns):
    model = TabSynSynthesizer(epochs=epochs)
    for step in (lambda: model.fit(sample_data[columns]), lambda: model.sample(3, return_dataframe=True)):
        caplog.clear()
        step()
        assert [r.levelname for r in caplog.records if "copies of real training rows" in r.message] == ["WARNING"]
