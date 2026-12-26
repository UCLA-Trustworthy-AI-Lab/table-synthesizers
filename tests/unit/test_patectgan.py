import io
import math
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from stg.PATECTGAN import patectgan as module
from stg.PATECTGAN.patectgan import PATECTGAN
from stg.PATECTGAN.pate import Teachers, vote_sigma, zcdp_epsilon

pytestmark = [pytest.mark.gpu, pytest.mark.filterwarnings("ignore:PATECTGAN:UserWarning")]

FAST = {"epochs": 2, "batch_size": 10, "verbose": False, "warm_start_steps": 2, "cuda": False}
DOMAIN = {"x": (-5, 5), "sex": ["f", "m"], "label": (0, 5)}


def _table(rows=400):
    rng = np.random.default_rng(0)
    return pd.DataFrame({"x": rng.normal(size=rows), "sex": rng.choice(["f", "m"], rows),
                         "label": rng.choice([0, 2, 5], rows)})


def test_patectgan_initialization():
    model = PATECTGAN(epochs=1)
    assert model._epochs == 1


def test_patectgan_fit_and_sample(sample_data):
    model = PATECTGAN(**FAST)
    model.fit(sample_data)
    samples = model.sample(10, return_dataframe=True)
    assert len(samples) == 10
    assert list(samples.columns) == list(sample_data.columns)


@pytest.mark.parametrize("setting", [{"noise_multiplier": 1e-3}, {"moments_order": 100}, {"pac": 10},
                                     {"loss": "wasserstein"}, {"regularization": None}])
def test_a_removed_setting_is_an_error(setting):
    with pytest.raises(ValueError, match=next(iter(setting))):
        PATECTGAN(**setting)


def test_an_unknown_setting_is_an_error():
    with pytest.raises(TypeError, match="epsilom"):
        PATECTGAN(epsilom=1)


@pytest.mark.parametrize("setting", [{"epsilon": 0}, {"epsilon": math.inf}, {"epsilon": math.nan}, {"delta": 0},
                                     {"delta": 1}, {"epochs": None}, {"num_teachers": 1}])
def test_a_setting_that_gives_no_privacy_is_an_error(setting):
    with pytest.raises(ValueError, match=next(iter(setting))):
        PATECTGAN(**setting)


def test_the_types_come_back():
    table = _table()
    table["flag"] = table["x"] > 0
    table["count"] = np.arange(len(table)) % 7
    table.loc[::5, "sex"] = None
    model = PATECTGAN(**{**FAST, "warm_start_steps": 200}, seed=0, domain={"count": (0, 6)})
    model.fit(table)
    out = model.sample(500, return_dataframe=True)
    assert out.dtypes.to_dict() == table.dtypes.to_dict()
    assert set(out["sex"].dropna()) <= {"f", "m"} and out["sex"].isna().any()
    assert set(out["count"]) <= set(range(7))


# --- Differential privacy (#114) ---

def _teachers(rows, owner, count=4, seed=0):
    return Teachers(rows, owner, count, (8,), 1e-2, torch.Generator().manual_seed(seed))


def test_one_row_changes_only_one_teacher():
    """Add one row. The other teachers must stay the same to the last bit."""
    torch.manual_seed(0)
    rows, extra = torch.randn(40, 3), torch.full((1, 3), 50.0)
    owner = torch.randint(4, (40,))
    small = _teachers(rows, owner)
    large = _teachers(torch.cat([rows[:20], extra, rows[20:]]), torch.cat([owner[:20], torch.tensor([2]), owner[20:]]))
    for _ in range(10):
        fake = torch.randn(4, 16, 3)
        small.step(fake)
        large.step(fake)
    for a, b in zip(small.weights + small.biases, large.weights + large.biases):
        assert [torch.equal(a[t], b[t]) for t in range(4)] == [True, True, False, True]
    question = torch.randn(1000, 3)
    assert (small.noisy_votes(question, 0.0) - large.noisy_votes(question, 0.0)).abs().max() <= 1


def test_each_teacher_sees_only_its_own_rows():
    owner = torch.tensor([0, 1, 3, 0, 3, 3])  # teacher 2 has no rows
    batch = _teachers((owner + 1.0).unsqueeze(1), owner).real_batch(50)
    assert batch.squeeze(-1).tolist() == [[1.0] * 50, [2.0] * 50, [0.0] * 50, [4.0] * 50]


def test_a_teacher_step_does_not_change_the_student(monkeypatch):
    checks = []
    step = Teachers.step

    def checked_step(teachers, fake):
        student = [p.clone() for p in model.student_disc.parameters()]
        step(teachers, fake)
        checks.append(all(torch.equal(a, b) for a, b in zip(student, model.student_disc.parameters())))

    monkeypatch.setattr(module.Teachers, "step", checked_step)
    model = PATECTGAN(**FAST)
    model.fit(_table())
    assert len(checks) == 2 * 2 and all(checks)


@pytest.mark.parametrize("epsilon", [0.1, 1.0, 10.0])
@pytest.mark.parametrize("labels", [10, 10_000])
def test_the_noise_uses_the_budget_exactly(epsilon, labels):
    sigma = vote_sigma(labels, epsilon, 1e-5)
    assert zcdp_epsilon(labels / (2 * sigma ** 2), 1e-5) == pytest.approx(epsilon)


def test_the_noise_is_on_each_label():
    noise = _teachers(torch.zeros(4, 3), torch.arange(4)).noisy_votes(torch.zeros(100_000, 3), 7.0)
    assert noise.std().item() == pytest.approx(7, rel=0.02)
    assert len(noise.unique()) > 90_000


def test_the_training_spends_the_budget_and_not_more(monkeypatch):
    """Count each use of the data: the statistics (epsilon) and the labels (rho)."""
    pure, labels = [], []
    tree, vrange, votes = module.fit_tree, module.PrivateColumnsMixin._encode_numbers, Teachers.noisy_votes
    monkeypatch.setattr(module, "fit_tree", lambda *a: pure.append(a[5]) or tree(*a))

    def encode_numbers(self, series, epsilon, rng):
        result = vrange(self, series, epsilon, rng)
        pure.append(epsilon - result[2])
        return result

    monkeypatch.setattr(module.PrivateColumnsMixin, "_encode_numbers", encode_numbers)
    monkeypatch.setattr(Teachers, "noisy_votes", lambda self, q, sigma: labels.append((len(q), sigma)) or votes(self, q, sigma))
    model = PATECTGAN(**FAST, epsilon=2.0, delta=1e-6)
    model.fit(_table())
    rho = sum(count / (2 * sigma ** 2) for count, sigma in labels)
    assert sum(pure) == pytest.approx(1.0)
    assert sum(pure) + zcdp_epsilon(rho, 1e-6) == pytest.approx(2.0)


def test_the_model_and_the_checkpoint_hold_no_rows_and_no_teachers():
    table = _table()
    info = {"transform_info": {"label": {"original_dtype": "categorical", "transformed_dtypes": {"label": "categorical"},
                                         "empirical_dist": [0.123456789, 0.876543211]}}}
    model = PATECTGAN(data_info=info, **FAST)
    model.fit(table)
    buffer = io.BytesIO()
    torch.save(model.get_state(), buffer)
    scaled = table["x"].to_numpy()
    state = {k: v for k, v in vars(model).items() if k != "timer"}  # a timer cannot be pickled
    for saved in (pickle.dumps(state), buffer.getvalue()):
        for value in [*scaled, 0.123456789]:
            for kind in ("<f8", ">f8"):
                assert np.array([value], kind).tobytes() not in saved
        # 4 bytes are short: in 1 of 6 runs, one value was equal to a part of a weight by chance.
        assert sum(np.array([value], "<f4").tobytes() in saved for value in scaled) < 4
        assert b"Teachers" not in saved
    assert not any(isinstance(v, (Teachers, pd.DataFrame, DataLoader)) for v in vars(model).values())
    assert model.encoded_data is None and not model.encoders


def test_the_model_does_not_show_which_categories_are_in_the_data():
    """main.py gives a DataLoader. With a domain, nothing may show that the label 9 does not occur."""
    info = {"transform_info": {"c": {"original_dtype": "categorical", "start_idx": 0, "end_idx": 1,
                                     "transformed_dtypes": {"c": "categorical"}, "empirical_dist": []}}}
    model = PATECTGAN(data_info=info, **FAST, domain={"c": [0, 5, 9]}, missing_columns=[])
    model.fit(DataLoader(torch.tensor([[0.0], [5.0]] * 50), batch_size=10))
    ((_, dtype, domain),) = model._columns
    assert list(dtype.categories) == list(domain.values) == [0, 5, 9]


def test_an_old_checkpoint_is_refused(tmp_path):
    torch.save({"cond_generator": None, "generator": {}}, tmp_path / "old.pt")
    with pytest.raises(ValueError, match="train again"):
        PATECTGAN().load_state(tmp_path / "old.pt")


def test_without_a_seed_the_noise_ignores_the_global_state():
    outputs = []
    for _ in range(2):
        np.random.seed(0)
        torch.manual_seed(0)
        model = PATECTGAN(**FAST)
        model.fit(_table())
        outputs.append([tuple(p.flatten()[:5].tolist()) for p in model.student_disc.parameters()])
    assert outputs[0] != outputs[1]


def test_a_seed_gives_the_same_model():
    outputs = []
    for _ in range(2):
        model = PATECTGAN(**FAST, seed=3)
        model.fit(_table())
        outputs.append(model.sample(50, return_dataframe=True))
    pd.testing.assert_frame_equal(*outputs)


def test_the_limits_of_the_guarantee_are_visible(capsys):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # as an import of stg.TabDiff does
        PATECTGAN(**FAST, seed=0).fit(_table())
        out = capsys.readouterr().out
        for text in ("categories of ['sex']", "missing values comes from the data", "NO privacy guarantee"):
            assert text in out, text
        PATECTGAN(**FAST, domain=DOMAIN, missing_columns=[], epsilon=2).fit(_table())
        out = capsys.readouterr().out
    assert "total privacy budget epsilon = 2, delta = 1e-05" in out and "warning" not in out
