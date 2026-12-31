"""A range in `domain` can use the original units of a column, although the table has z-scores."""
import copy
import math

import pytest

from stg.private_table import domain_in_table_units

TRANSFORMERS = {
    "age": {"transformer_parameters": {"mean_": 40.0, "std_": 10.0}, "transformed_surfixes": ["_zscore"]},
    "constant": {"transformer_parameters": {"mean_": 3.0, "std_": 0.0}, "transformed_surfixes": ["_zscore"]},
    "city": {"transformer_parameters": {"category_to_label": {"LA": 0, "SF": 1}},
             "transformed_surfixes": ["_classLabels"]},
    "old": {"transformed_surfixes": ["_zscore"]},   # a file without the mean
}


def _convert(domain):
    return domain_in_table_units({"epsilon": 1, "domain": domain}, TRANSFORMERS)


def test_a_range_in_original_units_becomes_a_range_of_z_scores():
    config = {"epsilon": 1, "domain": {"age": [0, 120]}}
    before = copy.deepcopy(config)
    assert domain_in_table_units(config, TRANSFORMERS) == {"epsilon": 1, "domain": {"age_zscore": (-4.0, 8.0)}}
    assert config == before, "the run folder and W&B get this config"


@pytest.mark.parametrize("domain", [{"age_zscore": [-2, 3]}, {"city_classLabels": [0, 1, 2]}, {"unknown": [0, 1]}])
def test_other_names_do_not_change(domain):
    """The model itself refuses a name that is not in the table."""
    assert _convert(domain)["domain"] == domain


@pytest.mark.parametrize("config", [{}, {"domain": None}, {"domain": {}}])
def test_a_config_without_a_domain_does_not_change(config):
    assert domain_in_table_units(config, TRANSFORMERS) == config


def test_a_column_whose_name_is_the_same_in_the_table_does_not_change():
    transformers = {"age": {"transformer_parameters": {"mean_": 40.0, "std_": 10.0}, "transformed_surfixes": [""]}}
    assert domain_in_table_units({"domain": {"age": [0, 1]}}, transformers)["domain"] == {"age": [0, 1]}


@pytest.mark.parametrize("domain, text", [
    ({"age": [0, 120], "age_zscore": [-4, 4]}, "two times"),
    ({"age": [120, 0]}, "low, high"),
    ({"age": [0]}, "low, high"),
    ({"age": 120}, "low, high"),
    ({"age": ["0", "120"]}, "low, high"),
    ({"age": [0, math.inf]}, "low, high"),
    ({"city": ["LA", "SF"]}, "city_classLabels"),
    ({"constant": [0, 5]}, "constant_zscore"),
    ({"old": [0, 5]}, "old_zscore"),
])
def test_a_range_that_cannot_work_is_refused(domain, text):
    with pytest.raises(ValueError, match=text):
        _convert(domain)
