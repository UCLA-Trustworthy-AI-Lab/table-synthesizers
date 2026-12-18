"""TableSynthesizer gives the config to the model class (#78)."""

from stg import tableSynthesizer
from stg.base import BaseSynthesizer
from stg.tableSynthesizer import TableSynthesizer


class _Recorder(BaseSynthesizer):
    """A model class that keeps the keyword arguments that it gets."""

    def __init__(self, data_info=None, **kwargs):
        self.kwargs = kwargs


def test_the_run_key_model_does_not_reach_the_model_class(monkeypatch):
    """main.py's config names the synthesizer in "model". The model class must not get it."""
    monkeypatch.setitem(tableSynthesizer.DEFAULT_MODELS, "Recorder", _Recorder)
    ts = TableSynthesizer("Recorder", config={"model": "Recorder", "N": 7, "epochs": 2})
    assert "model" not in ts.model.kwargs
    assert ts.model.kwargs["epochs"] == 2


def test_a_model_key_with_another_value_reaches_the_model_class(monkeypatch):
    """A "model" key that does not name the synthesizer is a model parameter, so keep it."""
    monkeypatch.setitem(tableSynthesizer.DEFAULT_MODELS, "Recorder", _Recorder)
    ts = TableSynthesizer("Recorder", config={"model": "gpt-x"})
    assert ts.model.kwargs["model"] == "gpt-x"


def test_the_config_of_the_caller_does_not_change(monkeypatch):
    monkeypatch.setitem(tableSynthesizer.DEFAULT_MODELS, "Recorder", _Recorder)
    config = {"model": "Recorder", "N": 7}
    TableSynthesizer("Recorder", config=config)
    assert config == {"model": "Recorder", "N": 7}
