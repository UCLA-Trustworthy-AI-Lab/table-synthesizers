import math
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

from stg.DPCART import dpcart
from stg.DPCART.dpcart_synthesizer import DPCARTSynthesizer

pytestmark = pytest.mark.filterwarnings("ignore:DPCART:UserWarning")

def test_dpcart_initialization():
    """Test that DPCART can be initialized."""
    model = DPCARTSynthesizer()
    with pytest.raises(RuntimeError, match="trained"):
        model.sample(5)

def test_dpcart_fit_and_sample(sample_data):
    """Test DPCART training and sampling."""
    model = DPCARTSynthesizer(max_depth=5, epsilon_per_tree=1.0)
    
    model.fit(sample_data)
    
    samples = model.sample(10, return_dataframe=True)
    
    assert len(samples) == 10
    assert samples.shape[1] == sample_data.shape[1]

def test_dpcart_save_load(sample_data, tmp_path):
    """Test saving and loading."""
    model = DPCARTSynthesizer(random_state=0)
    model.fit(sample_data)
    loaded_model = pickle.loads(pickle.dumps(model))
    pd.testing.assert_frame_equal(loaded_model.sample(10, return_dataframe=True),
                                  model.sample(10, return_dataframe=True))


@pytest.mark.parametrize("name", ["epsilon", "epsilon_per_treee", "delta"])
def test_dpcart_refuses_a_setting_that_it_does_not_have(name):
    """An ignored privacy setting would run with the default budget and no error."""
    with pytest.raises(TypeError, match=f"{name}.*epsilon_per_tree"):
        DPCARTSynthesizer(**{name: 0.1})


def test_dpcart_accepts_a_config_file_and_shared_settings():
    config = {"model_type": "cpu", "epsilon_per_tree": 0.5, "description": "d", "speedup": "1x",
              "quality": "Medium", "epochs": 1, "batch_size": 32, "seed": 1}
    assert DPCARTSynthesizer(**config).epsilon_per_tree == 0.5


# --- Samples, not averages (#86) ---

def _table(rows=1000):
    """Whole-number labels with gaps, as main.py can give them, a text column, and y that follows the label."""
    rng = np.random.default_rng(0)
    label = rng.choice([0, 2, 5], rows, p=[0.5, 0.3, 0.2])
    return pd.DataFrame({"x": rng.normal(size=rows), "label": label, "text": rng.choice(["a", "b", "c"], rows),
                         "y": label * 10 + rng.normal(size=rows)})


DATA_INFO = {"transform_info": {"label": {"original_dtype": "categorical", "empirical_dist": [0.123456789, 0.876543211],
                                          "transformed_dtypes": {"label": "categorical"}}}}


def _fit(epsilon_per_tree=1.0, random_state=0, table=None, **kwargs):
    model = DPCARTSynthesizer(DATA_INFO, epsilon_per_tree=epsilon_per_tree, random_state=random_state, **kwargs)
    model.fit(_table() if table is None else table)
    return model


@pytest.mark.parametrize("epsilon_per_tree", [0.01, 1.0, 1e6])
def test_labels_in_data_info_stay_valid(epsilon_per_tree):
    model = _fit(epsilon_per_tree)
    assert set(model.sample(500, return_dataframe=True)["label"]) <= {0, 2, 5}
    assert set(model.generate(500)[:, 1].tolist()) <= {0, 2, 5}


def test_each_column_keeps_its_distribution_at_epsilon_1():
    real = _table()
    for seed in range(5):
        synthetic = _fit(1.0, random_state=seed).sample(2000, return_dataframe=True)
        for col in ("x", "y"):
            assert synthetic[col].std() == pytest.approx(real[col].std(), rel=0.3), (seed, col)
        for col in ("label", "text"):
            shares = synthetic[col].value_counts(normalize=True) - real[col].value_counts(normalize=True)
            assert shares.abs().max() < 0.1, (seed, col)


def test_the_relation_between_columns_survives_at_epsilon_1():
    for seed in range(5):
        synthetic = _fit(1.0, random_state=seed).sample(2000, return_dataframe=True)
        assert synthetic["label"].astype(float).corr(synthetic["y"]) > 0.8, seed


def test_a_small_epsilon_hides_the_relation():
    """If this fails, the noise does not follow epsilon."""
    domain = {"label": [0, 2, 5], "x": (-5, 5), "y": (-5, 60)}
    relations = []
    for seed in range(20):
        synthetic = _fit(0.001, random_state=seed, domain=domain).sample(2000, return_dataframe=True)
        relations.append(np.nan_to_num(synthetic["label"].astype(float).corr(synthetic["y"])))
    assert abs(np.mean(relations)) < 0.3


def test_a_range_that_the_noise_hides_gives_a_warning():
    with pytest.warns(UserWarning, match="range of 'x'"):
        _fit(0.01)


def test_seed_is_used_when_random_state_is_not_set():
    a, b, c = (_fit(random_state=None, seed=seed).sample(50, return_dataframe=True) for seed in (1, 1, 2))
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(c)


def test_a_second_fit_replaces_the_columns():
    model = _fit()
    model.fit(_table())
    assert sorted(model.numeric_cols + model.categorical_cols) == ["label", "text", "x", "y"]


def test_a_tensor_sample_does_not_change_the_next_dataframe_sample():
    model = _fit()
    before = model.sample(200, return_dataframe=True)
    model.sample(1)
    pd.testing.assert_frame_equal(before, model.sample(200, return_dataframe=True))


def test_the_types_and_the_missing_values_come_back():
    n = 2000
    rng = np.random.default_rng(0)
    table = pd.DataFrame({"i": rng.integers(0, 6, n), "b": rng.random(n) < 0.3, "f": rng.normal(size=n),
                          "t": rng.choice(["u", "v"], n)})
    table.loc[::4, "f"] = np.nan
    table.loc[::5, "t"] = None
    out = _fit(5.0, table=table).sample(2000, return_dataframe=True)
    assert out["i"].dtype == table["i"].dtype and out["b"].dtype == bool
    assert set(out["i"]) <= set(range(8))
    assert out["i"].value_counts(normalize=True)[range(6)].min() > 0.1  # one cell for each whole number
    assert out["f"].isna().mean() == pytest.approx(0.25, abs=0.05)
    assert out["t"].isna().mean() == pytest.approx(0.2, abs=0.05)
    assert out["b"].mean() == pytest.approx(0.3, abs=0.05)


# --- Differential privacy (#122) ---

def test_the_budget_is_one_tree_for_each_column():
    assert _fit(0.5).total_epsilon == 2.0


@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan")])
def test_a_budget_that_gives_no_privacy_is_an_error(value):
    with pytest.raises(ValueError, match="epsilon_per_tree"):
        DPCARTSynthesizer(epsilon_per_tree=value)


def test_no_real_value_is_in_the_output_or_in_the_saved_model():
    real = _table()
    model = _fit(1e6)  # no noise, which is the worst case
    out = model.sample(5000, return_dataframe=True)
    saved = pickle.dumps(model)
    for col in ("x", "y"):
        assert not set(out[col]) & set(real[col]), col
        assert not any(np.float64(v).tobytes() in saved for v in real[col]), col
    assert np.float64(0.123456789).tobytes() not in saved  # the exact class shares of data_info
    assert not any(b"\x47" + np.array([v], ">f8").tobytes() in saved for v in (0.123456789,))  # pickle of a float


def test_an_outlier_does_not_change_the_range():
    table = _table()
    table.loc[0, "x"] = 1e9
    out = _fit(table=table).sample(5000, return_dataframe=True)
    assert out["x"].abs().max() <= 8


def test_noise_does_not_give_absurd_ranges():
    values = np.random.default_rng(0).normal(size=1000)
    for seed in range(2000):
        low, high, found = dpcart.private_range(values, 0.33, np.random.default_rng(seed))
        assert found and -8 <= low < high <= 8, seed


@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e6])
@pytest.mark.parametrize("shift", [-50, 0, 50])
def test_the_range_holds_most_of_the_values(scale, shift):
    """Also for values around 0, and for two groups that are far apart."""
    rng = np.random.default_rng(0)
    values = np.concatenate([rng.normal(size=600), rng.normal(size=400) + shift]) * scale
    lost = []
    for seed in range(200):
        low, high, _ = dpcart.private_range(values, 0.33, np.random.default_rng(seed))
        lost.append(np.mean((values < low) | (values > high)))
        assert high - low < 8 * (values.max() - values.min()), seed
    assert np.quantile(lost, 0.95) < 0.1


def test_the_range_leaves_out_empty_ends():
    years = np.random.default_rng(0).integers(1990, 2021, 1000).astype(float)
    ranges = [dpcart.private_range(years, 0.33, np.random.default_rng(seed)) for seed in range(100)]
    assert np.mean([high - low <= 512 for low, high, _ in ranges]) > 0.75


def test_sampling_does_not_change_the_model():
    model = _fit()
    trees = pickle.dumps(model._trees)
    model.sample(50)
    assert pickle.dumps(model._trees) == trees


def test_without_a_seed_the_noise_ignores_the_global_state():
    """np.random.seed() is easy to guess, so it must not control the noise."""
    outputs = []
    for _ in range(2):
        np.random.seed(0)
        outputs.append(_fit(random_state=None).sample(50, return_dataframe=True))
    assert not outputs[0].equals(outputs[1])


DOMAIN = {"label": [0, 2, 5, 7], "text": ["a", "b", "c", "never seen"], "x": (-5, 5), "y": (0, 60)}


def test_facts_that_come_from_the_data_give_a_warning():
    with pytest.warns(UserWarning, match="categories of .'label', 'text'."):
        _fit()
    with pytest.warns(UserWarning, match="missing values comes from the data"):
        _fit()


def test_the_limits_of_the_guarantee_are_visible_when_warnings_are_off(capsys):
    """Some modules of stg turn all warnings off, so main.py users would not see them."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _fit(0.01)
    out = capsys.readouterr().out
    for text in ("the categories of ['label', 'text']", "missing values comes from the data",
                 "hides the range of 'x'", "seed is set"):
        assert text in out, text


def test_a_complete_domain_gives_no_warning(capsys):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = _fit(domain=DOMAIN, missing_columns=[], random_state=None)
    assert "privacy budget epsilon = 4 " in capsys.readouterr().out
    out = model.sample(2000, return_dataframe=True)
    assert out["x"].between(-5, 5).all() and out["y"].between(0, 60).all()


@pytest.mark.parametrize("kwargs", [{"random_state": 0}, {"random_state": None, "seed": 0}])
def test_a_seed_gives_a_warning_and_no_guarantee(kwargs, capsys):
    with pytest.warns(UserWarning, match="seed is set"):
        _fit(domain=DOMAIN, missing_columns=[], **kwargs)
    assert "NO privacy guarantee" in capsys.readouterr().out


@pytest.mark.parametrize("col", ["x", "text"])
def test_one_missing_value_does_not_change_the_model_form(col):
    """With missing_columns, the size of each leaf is the same with and without the only missing value."""
    with_missing = _table()
    with_missing[col] = with_missing[col].astype(object if col == "text" else float)
    with_missing.loc[0, col] = None
    sizes = [[d.size for d in _fit(table=t, domain=DOMAIN, missing_columns=[col])._domains]
             for t in (_table(), with_missing)]
    assert sizes[0] == sizes[1]
    with pytest.raises(ValueError, match=f"{col}.*missing_columns"):
        _fit(table=with_missing, domain=DOMAIN, missing_columns=[])


@pytest.mark.parametrize("ordered", [False, True])
def test_a_category_dtype_does_not_show_which_categories_are_in_the_data(ordered):
    """The dtype holds the categories of the data. With a domain, the model must not keep them."""
    table = pd.DataFrame({"c": pd.Categorical(["a", "b"] * 200, ordered=ordered)})
    found = set()
    for seed in range(10):  # the noise gives the unseen category a share in some of the runs
        model = _fit(0.05, random_state=seed, table=table, domain={"c": ["a", "b", "never seen"]}, missing_columns=[])
        assert [list(t.categories) for t in model._dtypes] == [["a", "b", "never seen"]]
        out = model.sample(500, return_dataframe=True)["c"]
        assert out.notna().all() and out.cat.ordered == ordered
        found |= set(out)
    assert found == {"a", "b", "never seen"}


def test_a_value_outside_the_domain():
    table = _table()
    with pytest.raises(ValueError, match="text.*domain"):
        _fit(table=table, domain={"text": ["a", "b"]})
    with pytest.raises(ValueError, match="nothing"):
        _fit(table=table, domain={"nothing": [1]})
    assert _fit(table=table, domain={"y": (0, 20)}).sample(500, return_dataframe=True)["y"].max() <= 20


def test_the_split_score_has_sensitivity_2():
    """One added row changes no score by more than SCORE_SENSITIVITY."""
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(3000):
        n_target = rng.integers(1, 6)
        left, right = (rng.integers(0, rng.choice([2, 5, 50]), n_target) for _ in range(2))
        before = dpcart._split_scores(np.vstack([left, left + right]))[0]
        for side in (0, 1):
            for b in range(n_target):
                row = np.eye(n_target, dtype=int)[b]
                l2, r2 = (left + row, right) if side == 0 else (left, right + row)
                worst = max(worst, abs(dpcart._split_scores(np.vstack([l2, l2 + r2]))[0] - before))
    assert 0.5 < worst <= dpcart.SCORE_SENSITIVITY


def test_the_noise_of_a_count_is_epsilon_dp():
    """P(count + noise = k) must not change by more than e^epsilon if the count changes by 1."""
    epsilon = 0.7
    noise = dpcart.geometric_noise(epsilon, 2_000_000, np.random.default_rng(0))
    p = np.bincount(noise[np.abs(noise) <= 5] + 5) / len(noise)
    ratios = np.log(p[1:] / p[:-1])
    assert np.abs(ratios).max() < epsilon + 0.03
    assert np.abs(ratios).min() > epsilon - 0.03  # and not more noise than necessary


def _event_rates(table, runs, epsilon):
    """Fit a complete model many times. Return the rate of some events that an attacker can look for."""
    events = np.zeros(4)
    for seed in range(runs):
        model = DPCARTSynthesizer(DATA_INFO, epsilon_per_tree=epsilon, random_state=seed, max_depth=1)
        model.domain = {"x": (0, 1), "label": [0, 2]}
        model.fit(table)
        tree = model._trees[1]
        leaf = tree if isinstance(tree, dpcart.Leaf) else tree.right
        events += [model._noisy_rows > len(table) - 0.5, model._trees[0].probabilities[-1] > 0,
                   leaf.probabilities[1] > 0, leaf.probabilities[1] > 0.5]
    return events / runs


def test_one_row_does_not_change_the_rate_of_an_event_too_much():
    """An audit of the complete fit(). It can find an error in the mechanism, but it is not a proof."""
    epsilon, runs = 0.5, 4000
    small = pd.DataFrame({"x": [0.01] * 12, "label": [0] * 12})
    large = pd.concat([small, pd.DataFrame({"x": [0.99], "label": [2]})], ignore_index=True)
    a, b = _event_rates(small, runs, epsilon), _event_rates(large, runs, epsilon)
    limit, margin = math.exp(2 * epsilon), 4 * math.sqrt(0.25 / runs)
    assert (b <= limit * a + margin * (1 + limit)).all() and (a <= limit * b + margin * (1 + limit)).all(), (a, b)
    assert (1 - b <= limit * (1 - a) + margin * (1 + limit)).all(), (a, b)
    assert np.abs(a - b).max() > 0.03  # the events do depend on the row
