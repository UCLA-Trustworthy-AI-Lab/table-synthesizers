"""A tensor sample must use the label codes of the training table, not of the sampled rows."""
import importlib

import numpy as np
import pandas as pd
import pytest

from stg.table_facts import TableFacts

WRAPPERS = {
    "SMOTE": "SMOTE.smote_synthesizer", "ARF": "ARF.arf_synthesizer", "NFlow": "NFlow.nflow_synthesizer",
    "GREAT": "GREAT.great_synthesizer", "BayesianNetwork": "BayesianNetwork.bayesian_network_synthesizer",
    "AutoDiff": "AutoDiff.autodiff_synthesizer", "GaussianCopula": "GaussianCopula.gaussian_copula_synthesizer",
    "CLLM": "CLLM.cllm_synthesizer", "TabPFGen": "TabPFGen.tabpfgen_synthesizer",
    "TabDiff": "TabDiff.tabdiff_synthesizer", "TabSyn": "TabSyn.tabsyn_synthesizer",
    "TabPFNUnsupervised": "TabPFNUnsupervised.tabpfn_unsupervised_synthesizer",
}


def _wrapper(name, training, synthetic):
    """The wrapper after a training. A fixed table replaces the output of the model."""
    try:
        module = importlib.import_module(f"stg.{WRAPPERS[name]}")
    except ImportError as exc:
        pytest.skip(f"{name}: {exc}")
    cls = getattr(module, f"{name}Synthesizer")
    wrapper = cls.__new__(cls)
    wrapper.stored_data = training   # SMOTE, TabPFGen and TabPFNUnsupervised keep the table
    wrapper._table = TableFacts(training)
    if name == "TabDiff":   # it does not keep the training table
        wrapper.stored_data = None
        wrapper._categories_to_tokens(training, ["text"])
    wrapper._generate = lambda *args, **kwargs: synthetic.copy()
    return wrapper


@pytest.mark.parametrize("method", ["sample", "generate"])
@pytest.mark.parametrize("model", list(WRAPPERS))
def test_tensor_sample_has_the_label_codes_of_the_training(model, method):
    training = pd.DataFrame({"x": np.arange(6.0), "text": ["a", "b", "c", "a", "b", "c"]})
    synthetic = pd.DataFrame({"x": [1.0, 2.0, 3.0], "text": ["c", "b", "c"]})   # no "a"
    out = getattr(_wrapper(model, training, synthetic), method)(3)
    assert out.tolist() == [[1.0, 2.0], [2.0, 1.0], [3.0, 2.0]]


@pytest.mark.parametrize("model", ["ARF", "NFlow", "GREAT", "BayesianNetwork", "AutoDiff", "GaussianCopula", "CLLM"])
def test_tensor_sample_accepts_numbers_and_flags_as_text(model):
    training = pd.DataFrame({"flag": [True, False, True], "i": [7, 20, 7]})
    synthetic = pd.DataFrame({"flag": ["True", "False"], "i": ["20", "7"]}, dtype=object)
    assert _wrapper(model, training, synthetic).sample(2).tolist() == [[1.0, 20.0], [0.0, 7.0]]


def test_tabdiff_that_copies_rows_uses_the_labels_of_its_table():
    training = pd.DataFrame({"text": ["a", "b", "c"]})
    model = _wrapper("TabDiff", training, pd.DataFrame({"text": ["c", "b"]}))
    model._token_columns = {}
    model.stored_data = training
    assert model.sample(2).tolist() == [[2.0], [1.0]]


@pytest.mark.parametrize("series, training, expected", [
    (["c", None, "b"], ["a", "b", "c"], [2, -1, 1]),
    (["new", "c"], ["a", "b", "c"], [3, 2]),                   # not in the training: a code after the known labels
    (["7", "20"], pd.Series([0, 7, 20], dtype=object), [1, 2]),   # a model can give a label back as text
    (["True", "False"], pd.Series([True, False]), [1, 0]),
])
def test_label_codes(series, training, expected):
    from stg.label_codes import label_codes
    assert label_codes(pd.Series(series, dtype=object), pd.Series(training)).tolist() == expected


def test_label_codes_keep_the_order_of_a_category_column():
    from stg.label_codes import label_codes
    dtype = pd.CategoricalDtype(["low", "mid", "high"], ordered=True)
    training = pd.Series(["high", "low", "mid"], dtype=dtype)
    assert label_codes(pd.Series(["high", "mid"], dtype=dtype), training).tolist() == [2, 1]
