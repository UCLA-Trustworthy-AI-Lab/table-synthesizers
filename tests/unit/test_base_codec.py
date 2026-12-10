"""Tests for BaseSynthesizer's default DataFrame encode/decode contract.

decode_samples(encode(df)) must give back a DataFrame with the same columns,
in the same order, with the same dtypes as the training data.
"""

import numpy as np
import pandas as pd
import pytest

from stg.base import BaseSynthesizer
from stg.identity.identity import Identity

NO_MANAGERS = dict(enable_data_manager=False, enable_config_manager=False)


class _Codec(BaseSynthesizer):
    """Minimal concrete synthesizer: exercises only the base encode/decode."""

    def _train(self, train_data):
        pass

    def _generate(self, n, condition=None):
        raise NotImplementedError


@pytest.fixture
def mixed_df():
    # Categorical, integer and bool columns deliberately interleaved.
    return pd.DataFrame({
        'cat': ['a', 'b', 'a', 'c'],
        'age': np.array([20, 30, 40, 50], dtype='int64'),
        'flag': [True, False, True, True],
    })


def _round_trip(df):
    codec = _Codec(**NO_MANAGERS)
    encoded, _ = codec._encode_dataframe(df)
    return codec, encoded, codec.decode_samples(encoded.values)


def test_decode_preserves_column_order(mixed_df):
    _, _, out = _round_trip(mixed_df)
    assert list(out.columns) == ['cat', 'age', 'flag']


def test_decode_restores_int64_dtype(mixed_df):
    _, _, out = _round_trip(mixed_df)
    assert out['age'].dtype == np.dtype('int64')
    assert out['age'].tolist() == [20, 30, 40, 50]


def test_decode_rounds_continuous_output_for_integer_columns(mixed_df):
    codec, encoded, _ = _round_trip(mixed_df)
    samples = encoded.copy()
    samples['age_scaled'] = 0.26  # inverse MinMax over [20, 50] -> 27.8
    out = codec.decode_samples(samples.values)
    assert out['age'].dtype == np.dtype('int64')
    assert out['age'].tolist() == [28, 28, 28, 28]


def test_decode_restores_nullable_Int64_dtype():
    df = pd.DataFrame({'age': pd.array([1, 2, 3], dtype='Int64'), 'cat': ['x', 'y', 'x']})
    _, _, out = _round_trip(df)
    assert out['age'].dtype == pd.Int64Dtype()
    assert out['age'].tolist() == [1, 2, 3]


def test_decode_leaves_float_columns_unrounded():
    df = pd.DataFrame({'score': [0.25, 1.75, 3.5], 'cat': ['x', 'y', 'x']})
    _, _, out = _round_trip(df)
    assert out['score'].dtype == np.dtype('float64')
    assert np.allclose(out['score'].to_numpy(), [0.25, 1.75, 3.5])


def test_decode_rejects_wrong_width_samples(mixed_df):
    codec, encoded, _ = _round_trip(mixed_df)
    with pytest.raises(ValueError):
        codec.decode_samples(encoded.values[:, :-1])


def test_identity_sample_returns_input_schema(mixed_df):
    model = Identity(**NO_MANAGERS)
    model.fit(mixed_df)
    out = model.sample(len(mixed_df), return_dataframe=True)
    assert list(out.columns) == list(mixed_df.columns)
    assert out.dtypes.astype(str).tolist() == mixed_df.dtypes.astype(str).tolist()


# --- Refit resets encoder state -------------------------------------------

@pytest.fixture
def other_df():
    return pd.DataFrame({'x': [1.5, 2.5, 3.5]})


class _CustomCodec(_Codec):
    """Mirrors models (e.g. TabDDPM) that override _custom_encode_dataframe."""

    def _custom_encode_dataframe(self, df):
        return self._default_encode_dataframe(df)


def test_refit_drops_encoders_from_previous_schema(mixed_df, other_df):
    codec = _Codec(**NO_MANAGERS)
    codec._encode_dataframe(mixed_df)
    codec._encode_dataframe(other_df)
    assert list(codec.encoders) == ['x']


def test_refit_updates_auto_derived_data_info(mixed_df, other_df):
    model = Identity(**NO_MANAGERS)
    model.fit(mixed_df)
    model.fit(other_df)
    assert list(model.data_info['transform_info']) == ['x']
    assert model.data_info['encoded_width'] == 1


def test_refit_keeps_user_supplied_data_info(mixed_df, other_df):
    custom = {'transform_info': {}, 'encoded_width': 0, 'original_size': 0}
    model = Identity(data_info=custom, **NO_MANAGERS)
    model.fit(mixed_df)
    model.fit(other_df)
    assert model.data_info is custom


def test_refit_with_same_schema_round_trips(mixed_df):
    codec = _Codec(**NO_MANAGERS)
    codec._encode_dataframe(mixed_df)
    encoded, _ = codec._encode_dataframe(mixed_df)
    assert set(codec.encoders) == set(mixed_df.columns)
    pd.testing.assert_frame_equal(codec.decode_samples(encoded.values), mixed_df)


def test_refit_resets_encoders_for_custom_encoders(mixed_df, other_df):
    codec = _CustomCodec(**NO_MANAGERS)
    codec._encode_dataframe(mixed_df)
    codec._encode_dataframe(other_df)
    assert list(codec.encoders) == ['x']


def test_identity_refit_sample_uses_new_schema(mixed_df, other_df):
    model = Identity(**NO_MANAGERS)
    model.fit(mixed_df)
    model.fit(other_df)
    out = model.sample(len(other_df), return_dataframe=True)
    assert list(out.columns) == ['x']
    assert list(model.encoders) == ['x']


# --- Soft / all-zero one-hot rows decode to the nearest category ----------

def _decode_cat_rows(train_values, rows):
    """Fit on a single categorical column, then decode the given one-hot rows."""
    codec = _Codec(**NO_MANAGERS)
    codec._encode_dataframe(pd.DataFrame({'cat': train_values}))
    return codec.decode_samples(np.asarray(rows, dtype=float))['cat'].tolist()


def test_decode_all_zero_onehot_uses_most_frequent_category():
    # Categories sort as [a, b, c]; 'b' is the training mode, 'a' the first.
    assert _decode_cat_rows(['b', 'c', 'b', 'a'], [[0, 0, 0]]) == ['b']


def test_decode_onehot_tie_breaks_to_more_frequent_category():
    # b and c tie on value; c is more frequent in training.
    assert _decode_cat_rows(['a', 'c', 'c', 'b'], [[0, 0.5, 0.5]]) == ['c']


def test_decode_logits_summing_to_zero_pick_largest():
    assert _decode_cat_rows(['a', 'b', 'c'], [[-1.0, 1.0, 0.0]]) == ['b']


def test_decode_soft_onehot_picks_largest():
    assert _decode_cat_rows(['a', 'b', 'c'], [[0.2, 0.7, 0.1]]) == ['b']


def test_decode_exact_onehot_rows_unchanged():
    rows = [[1, 0, 0], [0, 0, 1], [0, 1, 0]]
    assert _decode_cat_rows(['a', 'b', 'c', 'c'], rows) == ['a', 'c', 'b']


def test_decode_categorical_never_none():
    rng = np.random.default_rng(0)
    rows = rng.random((50, 3))
    rows[::5] = 0.0
    decoded = _decode_cat_rows(['a', 'b', 'c', 'a'], rows)
    assert all(v in {'a', 'b', 'c'} for v in decoded)
