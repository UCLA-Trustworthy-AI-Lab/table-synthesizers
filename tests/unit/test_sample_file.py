"""The name and the format of the file with the samples."""
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from stg import sample_file

DAY = datetime(2026, 12, 31, 23, 59, tzinfo=timezone.utc)
TABLE = pd.DataFrame({"x_zscore": [0.5, -1.25], "c_classLabels": [0, 1]})


def _name(**changes):
    values = dict(run_id="r1", source="insurance", model="CTGAN", rows=1000, version="0.1.0", day=DAY)
    return sample_file.name(**{**values, **changes})


def test_the_name_has_all_parts_in_order():
    assert _name() == "r1_insurance_CTGAN_1000_0.1.0_20261231.csv"
    assert _name(source="credit_g", form="parquet") == "r1_credit_g_CTGAN_1000_0.1.0_20261231.parquet"


@pytest.mark.parametrize("source, part", [
    ("insurance.csv", "insurance"), ("s3://bucket/raw/insurance.parquet", "insurance"), ("my table (v2).TSV", "my-table-v2"),
    ("données.csv", "donn-es"), ("v1.2", "v1.2"), (None, "transform_output"), ("", "transform_output")])
def test_the_source_can_be_a_file_name_or_a_path(source, part):
    assert _name(source=source) == f"r1_{part}_CTGAN_1000_0.1.0_20261231.csv"


@pytest.mark.parametrize("source", ["../..", "...", 5, ["a"]])
def test_a_source_with_no_usable_name_is_refused(source):
    with pytest.raises(ValueError, match="source_filename"):
        _name(source=source)


def test_no_part_can_leave_the_folder():
    assert "/" not in _name(run_id="team/a", model="x/y")


def test_a_name_that_is_too_long_is_refused():
    with pytest.raises(ValueError, match="source_filename"):
        _name(source="a" * 300)


@pytest.mark.parametrize("form", ["csv", "tsv", "parquet"])
def test_a_table_survives_each_format(form):
    data = sample_file.to_bytes(TABLE, form)
    pd.testing.assert_frame_equal(sample_file.from_bytes(data, f"a_b.{form}"), TABLE)
    if form == "tsv":
        assert data.splitlines()[0] == b"x_zscore\tc_classLabels"


@pytest.mark.parametrize("form", ["xlsx", "", 1])
def test_an_unknown_format_is_refused(form):
    with pytest.raises(ValueError, match="csv, tsv, parquet"):
        sample_file.settings({"output_format": form})


def test_the_settings_do_not_go_to_the_model():
    config = {"epochs": 1, "source_filename": "a.csv", "output_format": "TSV"}
    assert sample_file.settings(config) == ({"epochs": 1}, "a.csv", "tsv")
    assert sample_file.settings({"epochs": 1}) == ({"epochs": 1}, None, "csv")


def test_the_version_is_the_version_of_this_checkout():
    setup = (Path(__file__).resolve().parents[2] / "setup.cfg").read_text()
    assert sample_file.package_version() == re.search(r"^version = (\S+)", setup, re.M).group(1)
