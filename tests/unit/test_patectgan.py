import pytest
import pandas as pd
import numpy as np
import torch
from stg.PATECTGAN.patectgan import PATECTGAN, Discriminator

pytestmark = pytest.mark.gpu

def test_patectgan_initialization():
    model = PATECTGAN(epochs=1)
    assert model._epochs == 1

def test_patectgan_fit_and_sample(sample_data):
    # Set episodes to minimal for speed
    model = PATECTGAN(epochs=1, batch_size=10, verbose=False, teacher_iters=1, student_iters=1)
    model.fit(sample_data)
    
    samples = model.sample(10, return_dataframe=True)
    
    assert len(samples) == 10
    assert samples.shape[1] == sample_data.shape[1]


@pytest.mark.parametrize("pac", [1, 2])
@pytest.mark.parametrize("loss", ["cross_entropy", "wasserstein"])
def test_r1_penalty_uses_the_output_before_the_sigmoid(loss, pac):
    """With one linear layer, the gradient on each row is the weight, so the penalty is exact."""
    disc = Discriminator(3, [], loss, pac=pac)
    penalty = disc.r1_penalty(torch.randn(8, 3) * 100, lambda_=1)
    assert penalty.item() == pytest.approx(disc.seq[0].weight.pow(2).sum().item() / 2, rel=1e-5)


@pytest.mark.parametrize("regularization", ["r1", "dragan", None])
def test_each_regularization_trains(sample_data, regularization):
    model = PATECTGAN(epochs=1, batch_size=10, verbose=False, teacher_iters=1, student_iters=1,
                      regularization=regularization)
    model.fit(sample_data)
    assert len(model.sample(10, return_dataframe=True)) == 10


def test_unknown_regularization_is_an_error():
    with pytest.raises(ValueError, match="regularization"):
        PATECTGAN(regularization="R1")
