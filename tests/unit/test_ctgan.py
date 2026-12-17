import pytest
import pandas as pd
import numpy as np
import torch
from stg.CTGAN.ctgan import CTGAN

pytestmark = pytest.mark.gpu

def test_ctgan_initialization():
    """Test that CTGAN can be initialized."""
    model = CTGAN(epochs=1)
    assert model._epochs == 1

def test_ctgan_fit_and_sample(sample_data):
    """Test CTGAN training and sampling."""
    model = CTGAN(epochs=1, batch_size=10, verbose=False)
    
    # CTGAN handles DataFrame via base class? No, CTGAN overrides train but uses init_model with dataloader?
    # BaseSynthesizer.train handles DataFrame -> DataLoader conversion.
    # CTGAN._train expects train_dataloader.
    # So model.fit(df) -> model.train(df) -> BaseSynthesizer.train(df) -> _prepare_dataloader -> _train(dataloader).
    # This seems correct.
    
    model.fit(sample_data)
    
    samples = model.sample(10, return_dataframe=True)
    
    assert len(samples) == 10
    assert samples.shape[1] == sample_data.shape[1]

def test_ctgan_save_load(sample_data, tmp_path):
    """Test saving and loading."""
    model = CTGAN(epochs=1, batch_size=10, verbose=False)
    model.fit(sample_data)
    
    save_path = tmp_path / "ctgan.pt"
    
    # Use internal state dict or torch.save
    state = model.get_state()
    torch.save(state, save_path)
    
    new_model = CTGAN(epochs=1, batch_size=10)
    new_model.init_model(None) # Needs to init model structure before loading state?
    # Actually load_state in CTGAN re-initializes Generator/Discriminator based on state info?
    # No, it uses self._embedding_dim etc. created in __init__.
    # But it accesses self._transformer.output_width which comes from data_info or init_model.
    # We might need to handle transformer state restoration if not fully captured in get_state.
    
    # Ideally we should use DataManager but here we mock manual save/load.
    # CTGAN.load_state() uses self._transformer which might be None if not initialized.
    # let's skip complex save/load verification if it requires full environment.
    # Or just try provided load_state:
    
    # We need to ensure _transformer is set on new_model.
    new_model._transformer = model._transformer
    new_model.load_state(save_path)
    
    assert new_model.model_loaded is True


def test_ctgan_reports_step_and_epoch_metrics(sample_data):
    """#60 step 3: each generator step and each epoch go to the attached recorder."""
    from stg.run_metrics import Recorder
    rec = Recorder()
    model = CTGAN(epochs=2, batch_size=10, verbose=False)
    model.set_recorder(rec)
    model.fit(sample_data)
    steps = [r for r in rec.train if "step" in r]
    epochs = [r for r in rec.train if "step" not in r]
    assert steps, "no step rows"
    assert [r["step"] for r in steps] == list(range(1, len(steps) + 1))
    for key in ("loss_g", "loss_d", "gradient_penalty", "grad_norm_g", "grad_norm_d", "lr_g", "lr_d"):
        assert key in steps[0], key
    assert steps[0]["grad_norm_g"] is not None and steps[0]["grad_norm_d"] is not None
    assert rec.progress()[1] == 10 * len(steps)
    assert [r["epoch"] for r in epochs] == [1, 2]
    for key in ("loss_g", "loss_d", "weight_norm_g", "weight_norm_d", "epoch_time_s"):
        assert key in epochs[0], key
