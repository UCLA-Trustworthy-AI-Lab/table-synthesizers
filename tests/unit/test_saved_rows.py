"""A saved model must not contain the training table. If the model needs the rows, the save gives a warning."""
import importlib
import io
import logging
import os
import pickle
import random
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch

N = 211   # no layer of a network has this size

NO_ROWS = {
    "CART": ("CART.cart_synthesizer", {}), "GaussianCopula": ("GaussianCopula.gaussian_copula_synthesizer", {}),
    "CTGAN": ("CTGAN.ctgan", {"epochs": 1}), "TVAE": ("TVAE.TVAE", {"epochs": 1}),
    "TabDDPM": ("TabDDPM.tabddpm", {"steps": 5}),
    "AutoDiff": ("AutoDiff.autodiff_synthesizer", {"n_epochs": 1, "diff_n_epochs": 1, "num_batches_per_epoch": 5}),
    "ARF": ("ARF.arf_synthesizer", {"num_trees": 5}), "NFlow": ("NFlow.nflow_synthesizer", {"n_iter": 2}),
    "GREAT": ("GREAT.great_synthesizer", {"n_iter": 1}),
}
CLASS = {"CTGAN": "CTGAN", "TVAE": "TVAE", "TabDDPM": "TabDDPM", "Identity": "Identity"}
_trained = {}


def _table(n=N):
    r = np.random.default_rng(0)
    return pd.DataFrame({"a": r.normal(50, 3, n), "i": r.integers(0, 9999, n), "flag": r.random(n) > 0.5,
                         "text": r.choice(["x", "y", "z"], n), "order": pd.Categorical(
                             r.choice(["low", "mid", "high"], n), ["low", "mid", "high"], ordered=True),
                         "b": r.normal(900, 9, n)})


def _model(name, module, config):
    try:
        cls = getattr(importlib.import_module(f"stg.{module}"), CLASS.get(name, f"{name}Synthesizer"))
        return cls(seed=0, **config)
    except ImportError as exc:
        pytest.skip(f"{name}: {exc}")


def _fit(name):
    if name not in _trained:
        model = _model(name, *NO_ROWS[name])
        _train(model, _table())
        _trained[name] = model
    return _trained[name]


def _train(model, table):
    # The base class of CTGAN, TVAE and TabDDPM takes a table in train()
    model.train(table)


def _rows_in(value):
    """Each object in a pickle of the value that has one entry for each training row.

    One column in sorted order is permitted: nobody can build the rows from it."""
    found, table = [], _table()
    numbers = set(table["a"].round(6)) | set(table["b"].round(6))

    class Finder(pickle.Pickler):
        def persistent_id(self, obj):
            if isinstance(obj, (pd.DataFrame, pd.Series, np.ndarray, torch.Tensor)):
                shape = tuple(obj.shape)
                if isinstance(obj, torch.Tensor):
                    size = obj.untyped_storage().nbytes() // obj.element_size()
                    shape += (N,) if size and size % N == 0 else ()   # a slice saves all rows
                    obj = obj.detach().cpu()
                one_column = len(obj.shape) == 1 or (len(obj.shape) == 2 and 1 in obj.shape)
                flat = np.asarray(obj).ravel() if one_column else None
            elif isinstance(obj, (list, tuple)):
                shape, flat = (len(obj),), (np.asarray(obj) if len(obj) and isinstance(obj[0], float) else None)
            else:
                return
            is_sorted = flat is not None and flat.dtype.kind in "iuf" and (np.diff(flat) >= 0).all()
            real = 0
            if flat is not None and flat.dtype.kind == "f":
                real = len(numbers & set(flat.astype(float).round(6)))
            if (N in shape or real > 5) and not is_sorted:
                found.append(f"{type(obj).__name__}{shape}")

    Finder(io.BytesIO()).dump(value)
    return found


def test_the_check_finds_rows():
    table = _table()
    assert _rows_in({"x": table}) and _rows_in(table["a"]) and _rows_in(torch.zeros(N, 2)[:0])
    assert not _rows_in(np.sort(table["a"].to_numpy()))


@pytest.mark.parametrize("model", list(NO_ROWS))
def test_saved_model_has_no_training_rows(model, caplog):
    fitted = _fit(model)
    with caplog.at_level(logging.WARNING):
        assert _rows_in(fitted) == []
        assert _rows_in(fitted.get_state()) == []
    assert not [r for r in caplog.records if "Do not share" in r.message]


def _sample(model, n=40):
    random.seed(1), np.random.seed(1), torch.manual_seed(1)
    return model.decode_samples(model.generate(n))


@pytest.mark.parametrize("model", ["GaussianCopula", "AutoDiff", "ARF", "NFlow", "TVAE", "TabDDPM", "CTGAN"])
def test_loaded_model_gives_the_same_samples_in_a_new_process(model, tmp_path):
    """A new process has a different order of text in a set."""
    fitted = _fit(model)
    (tmp_path / "model.pkl").write_bytes(pickle.dumps(fitted))
    script = ("import pickle, random, sys\nimport numpy as np, torch\n"
              "model = pickle.load(open(sys.argv[1] + '/model.pkl', 'rb'))\n"
              "random.seed(1), np.random.seed(1), torch.manual_seed(1)\n"
              "table = model.decode_samples(model.generate(40))\n"
              "assert model.sample(3).shape[0] == 3\n"
              "table.to_pickle(sys.argv[1] + '/table.pkl')\n")
    env = {**os.environ, "PYTHONHASHSEED": "7", "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    done = subprocess.run([sys.executable, "-c", script, str(tmp_path)], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    pd.testing.assert_frame_equal(pd.read_pickle(tmp_path / "table.pkl"), _sample(fitted))


def test_autodiff_state_gives_the_same_samples_in_a_new_model(tmp_path):
    fitted = _fit("AutoDiff")
    torch.save(fitted.get_state(), tmp_path / "model.pt")
    loaded = _model("AutoDiff", "AutoDiff.autodiff_synthesizer", {})
    loaded.load_state(tmp_path / "model.pt")
    pd.testing.assert_frame_equal(_sample(loaded), _sample(fitted))
    assert loaded.sample().shape == (N, 6)   # the default number of rows
    assert _rows_in(loaded) == []


def test_autodiff_state_holds_weights_and_no_network_object():
    """A file with a network object stops working if its code moves to a different module."""
    state = _fit("AutoDiff").get_state()

    class Finder(pickle.Pickler):
        def persistent_id(self, obj):
            assert not isinstance(obj, torch.nn.Module)

    Finder(io.BytesIO()).dump(state)
    assert state["network"] and state["score"]


def test_autodiff_without_a_training_has_an_empty_state():
    new, loaded = (_model("AutoDiff", "AutoDiff.autodiff_synthesizer", {}) for _ in range(2))
    loaded.load_state(new.get_state())
    with pytest.raises(RuntimeError, match="trained"):
        loaded.sample(3)


@pytest.mark.parametrize("model", ["GaussianCopula", "ARF", "NFlow"])
def test_an_old_file_loses_its_table_when_it_loads(model, caplog):
    new = _fit(model)
    state = {k: v for k, v in new.__getstate__().items() if k != "_table"}
    loaded = type(new).__new__(type(new))
    with caplog.at_level(logging.WARNING):
        loaded.__setstate__({**state, "stored_data": _table(), "_last_generated_df": _table()})
    assert _rows_in(loaded) == []
    assert len(loaded.sample(return_dataframe=True)) == N
    assert len([r for r in caplog.records if "Do not share" in r.message]) == 1


def test_old_autodiff_file_with_text_is_refused():
    """The label numbers of its text columns were not in the file."""
    new = _fit("AutoDiff")
    state = {k: v for k, v in new.__getstate__().items() if k not in ("_table", "_decoder")}
    loaded = type(new).__new__(type(new))
    with pytest.raises(ValueError, match="Train again"):
        loaded.__setstate__({**state, "stored_data": _table()})


def test_ctgan_trains_again_after_a_load():
    model = pickle.loads(pickle.dumps(_fit("CTGAN")))
    model.train(_table())
    assert model.sample(5, return_dataframe=True).shape == (5, 6)


NEEDS_ROWS = {
    "SMOTE": ("SMOTE.smote_synthesizer", {}), "TabPFGen": ("TabPFGen.tabpfgen_synthesizer", {"device": "cpu"}),
    "Identity": ("identity.identity", {}), "TabSyn": ("TabSyn.tabsyn_synthesizer", {"epochs": 1}),
    "TabDiff": ("TabDiff.tabdiff_synthesizer", {"epochs": 1}), "CLLM": ("CLLM.cllm_synthesizer", {"api_key": "x"}),
    "BayesianNetwork": ("BayesianNetwork.bayesian_network_synthesizer", {}),
}


@pytest.mark.parametrize("model", list(NEEDS_ROWS))
def test_a_model_that_needs_rows_gives_a_warning(model, caplog):
    fitted = _model(model, *NEEDS_ROWS[model])
    table = _table()[["a", "text", "b"]]
    _train(fitted, table)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        data = pickle.dumps(fitted)
    assert len([r for r in caplog.records if "Do not share" in r.message]) == 1
    assert pickle.loads(data) is not None


def test_cllm_keeps_only_its_example_rows():
    fitted = _model("CLLM", *NEEDS_ROWS["CLLM"])
    _train(fitted, _table())
    assert _rows_in(fitted) == [] and _rows_in(fitted.get_state()) == []
    other = _model("CLLM", *NEEDS_ROWS["CLLM"])
    other.load_state(fitted.get_state())
    other._generate = lambda *args, **kwargs: _table(3)
    assert other.sample(3).shape == (3, 6)


@pytest.mark.parametrize("model", ["BayesianNetwork"])   # the parameter selects the test in the Synthcity job of CI
def test_bayesian_network_with_common_values_has_no_rows(model, caplog):
    fitted = _model(model, *NEEDS_ROWS[model])
    table = _table()[["text", "flag"]].astype(str)
    table["c"] = np.where(table["text"] == "x", "p", "q")
    _train(fitted, table)
    with caplog.at_level(logging.WARNING):
        assert _rows_in(fitted) == []
    assert not [r for r in caplog.records if "Do not share" in r.message]
    assert len(fitted.sample(return_dataframe=True)) == N


@pytest.mark.parametrize("model", ["BayesianNetwork"])
def test_bayesian_network_with_one_rare_value_gives_a_warning(model):
    fitted = _model(model, *NEEDS_ROWS[model])
    table = _table()[["text", "flag"]].astype(str)
    table["c"] = np.where(table["text"] == "x", "p", "q")
    table.loc[0, "text"] = "rare"
    _train(fitted, table)
    assert "['text']" in fitted._rows_in_saved_model()


def test_an_old_cllm_file_loses_its_table_when_it_loads(caplog):
    new = _model("CLLM", *NEEDS_ROWS["CLLM"])
    _train(new, _table())
    by_state, by_pickle = _model("CLLM", *NEEDS_ROWS["CLLM"]), type(new).__new__(type(new))
    with caplog.at_level(logging.WARNING):
        by_state.load_state({**{k: v for k, v in new.get_state().items() if k != "table"}, "stored_data": _table()})
        by_pickle.__setstate__({**{k: v for k, v in vars(new).items() if k != "_table"}, "stored_data": _table()})
    assert len([r for r in caplog.records if "full training table" in r.message]) == 2
    for loaded in (by_state, by_pickle):
        assert _rows_in(loaded) == [] and loaded._table.n_rows == N


def test_gaussian_copula_with_kde_gives_a_warning():
    fitted = _model("GaussianCopula", "GaussianCopula.gaussian_copula_synthesizer", {"default_distribution": "gaussian_kde"})
    _train(fitted, _table())
    assert _rows_in(fitted) and "gaussian_kde" in fitted._rows_in_saved_model()


def test_an_old_ctgan_file_loses_its_rows_when_it_loads(caplog):
    new = _model("CTGAN", *NO_ROWS["CTGAN"])
    _train(new, _table())
    old_state = {**new.get_state(), "data_sampler": new._data_sampler}
    del new._data_sampler._class_counts   # an old file has no counts
    loaded = _model("CTGAN", *NO_ROWS["CTGAN"])
    with caplog.at_level(logging.WARNING):
        loaded.load_state(old_state)
    assert _rows_in(loaded) == [] and loaded.generate(5).shape[0] == 5
    assert len([r for r in caplog.records if "Do not share" in r.message]) == 1
