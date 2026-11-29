"""Unit tests for the feature engineering module (leakage, correctness)."""

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from ml.features import FEATURE_LIST, FEATURE_GROUPS, FEATURE_LIST_VERSION, build_features
from tests.fixtures.candle_factory import make_candles


def warm_features(candles: pd.DataFrame, warmup: int = 73) -> pd.DataFrame:
    """Feature rows whose rolling windows are fully populated."""
    feats = build_features(candles)
    return feats.iloc[warmup:].reset_index(drop=True)


@pytest.mark.unit
class TestBuildFeaturesContract:
    def test_columns_match_registry(self):
        feats = build_features(make_candles(n=120))
        assert list(feats.columns) == ['timestamp'] + FEATURE_LIST
        assert len(FEATURE_LIST) == 35
        # registry is the single source of truth: no duplicates, groups non-empty
        assert len(set(FEATURE_LIST)) == len(FEATURE_LIST)
        assert all(FEATURE_GROUPS.values())

    def test_unsorted_input_is_sorted(self):
        candles = make_candles(n=120)
        shuffled = candles.iloc[::-1].reset_index(drop=True)
        feats = build_features(shuffled)
        assert feats['timestamp'].is_monotonic_increasing

    def test_missing_columns_raise(self):
        with pytest.raises(ValueError, match='missing required columns'):
            build_features(pd.DataFrame({'timestamp': [1]}))

    def test_warmup_rows_have_no_nan(self):
        candles = make_candles(n=300)
        feats = warm_features(candles)
        assert not feats.isna().any().any()

    def test_constant_price_has_no_infinities(self):
        # degenerate case: a perfectly flat series leaves only features that
        # are mathematically undefined at zero variance as NaN (0/0 ratios,
        # corr with std=0); everything else stays finite - CatBoost consumes
        # NaN natively, and real series are never perfectly flat
        candles = make_candles(n=120, vol=0.0, drift=0.0, seed=3)
        feats = warm_features(candles)
        numeric = feats.drop(columns='timestamp')
        assert not np.isinf(numeric.to_numpy()).any()
        expected_nan = {'range_position_12', 'range_position_24',
                        'range_position_72', 'vol_ratio_12_72',
                        'volume_direction_corr_24'}
        nan_cols = set(numeric.columns[numeric.isna().any()])
        assert nan_cols == expected_nan

    def test_flat_candle_convention(self):
        # truly flat candles (high == low): no body, close trivially "in the
        # middle" - keeps values finite instead of 0/0 = NaN
        rows = [{'timestamp': datetime_(i), 'open': 100.0, 'high': 100.0,
                 'low': 100.0, 'close': 100.0, 'volume': 1000.0}
                for i in range(120)]
        feats = warm_features(pd.DataFrame(rows))
        assert (feats['body_range_ratio'] == 0.0).all()
        assert (feats['close_position_in_range'] == 0.5).all()
        assert (feats['body_range_mean_24'] == 0.0).all()
        assert not np.isinf(feats.drop(columns='timestamp').to_numpy()).any()


@pytest.mark.unit
class TestLeakage:
    def test_features_do_not_depend_on_future_candles(self):
        # acceptance test C2: features at moment t are identical whether or
        # not any candles after t exist - checked over the whole table
        candles = make_candles(n=400, seed=11)

        full = build_features(candles)
        for cut in (100, 199, 300):
            truncated = build_features(candles.iloc[:cut])
            left = full.iloc[:cut].reset_index(drop=True)
            assert left.equals(truncated), f"features diverge at cut={cut}"

    def test_features_do_not_depend_on_future_injections(self):
        # the same invariant from the other side: appending candles later in
        # time must not change the earlier rows
        candles = make_candles(n=300, seed=12)
        base = build_features(candles)

        later = make_candles(n=50, seed=99,
                             start=candles['timestamp'].iloc[-1] + timedelta(hours=1))
        extended = build_features(pd.concat([candles, later], ignore_index=True))
        assert base.equals(extended.iloc[:len(candles)].reset_index(drop=True))


@pytest.mark.unit
class TestFeatureValues:
    def test_rising_series_has_positive_momentum_and_range_position_one(self):
        candles = make_candles(n=200, drift=0.01, vol=0.0, seed=5)
        feats = warm_features(candles)
        assert (feats['momentum_12'] > 0).all()
        # close is always the window maximum -> range position exactly 1
        assert np.allclose(feats['range_position_24'], 1.0)
        assert (feats['up_fraction_24'] == 1.0).all()

    def test_falling_series_has_negative_momentum(self):
        candles = make_candles(n=200, drift=-0.01, vol=0.0, seed=5)
        feats = warm_features(candles)
        assert (feats['momentum_24'] < 0).all()
        assert (feats['range_position_12'] == 0.0).all()

    def test_log_ret_4_equals_sum_of_hourly_returns(self):
        candles = make_candles(n=120, seed=21)
        feats = build_features(candles)
        close = candles.sort_values('timestamp')['close']
        expected = np.log(close / close.shift(1)).rolling(4).sum()
        actual = feats['log_ret_4'].reset_index(drop=True)
        assert np.allclose(actual[4:], expected[4:])

    def test_range_position_is_bounded(self):
        candles = make_candles(n=300, seed=31)
        feats = warm_features(candles)
        for n in (12, 24, 72):
            col = feats[f'range_position_{n}']
            assert ((col >= 0) & (col <= 1)).all()

    def test_close_position_in_range_is_bounded(self):
        candles = make_candles(n=300, seed=32)
        feats = warm_features(candles)
        col = feats['close_position_in_range']
        assert ((col >= 0) & (col <= 1)).all()

    def test_session_features_encoding(self):
        candles = make_candles(n=100, seed=41)  # starts 07:00 UTC
        feats = build_features(candles)
        first = feats.iloc[72]  # 07:00 UTC (start + 3 days), windows fully warm
        assert first['is_session_open_hour'] == 1.0
        # 07:00 UTC = 3.5h before the 15:50 UTC close
        assert np.isclose(first['hours_to_session_close'], 15 + 50 / 60 - 7)
        # sin/cos encoding is on the unit circle
        assert np.isclose(first['hour_sin'] ** 2 + first['hour_cos'] ** 2, 1.0)

    def test_gap_features_detect_overnight_gap(self):
        # two sessions with an overnight break: Monday close 100 -> Tuesday
        # open 103 (gap +3%), the 103 candle does not reach back to 100
        rows = [
            {'timestamp': datetime_(i), 'open': 100.0, 'high': 100.5,
             'low': 99.5, 'close': 100.0, 'volume': 1000.0}
            for i in range(5)
        ]
        rows.append({'timestamp': datetime_(5) + timedelta(days=1),
                     'open': 103.0, 'high': 103.2, 'low': 102.0,
                     'close': 102.5, 'volume': 1000.0})
        feats = build_features(pd.DataFrame(rows))
        gap_row = feats.iloc[5]
        assert np.isclose(gap_row['gap_pct'], 0.03)
        assert gap_row['gap_filled'] == 0.0


def datetime_(hours: int):
    from datetime import datetime
    return datetime(2024, 1, 8, 10, 0) + timedelta(hours=hours)
