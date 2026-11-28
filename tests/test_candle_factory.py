import numpy as np
import pytest

from tests.fixtures.candle_factory import CANDLE_COLUMNS, make_candles


@pytest.mark.unit
class TestMakeCandles:
    def test_produces_expected_columns(self):
        df = make_candles(n=100)
        assert list(df.columns) == CANDLE_COLUMNS
        assert len(df) == 100

    def test_deterministic_with_same_seed(self):
        df1 = make_candles(n=100, seed=7)
        df2 = make_candles(n=100, seed=7)
        assert np.allclose(df1["close"], df2["close"])
        assert np.allclose(df1["volume"], df2["volume"])

    def test_different_seeds_differ(self):
        df1 = make_candles(n=100, seed=1)
        df2 = make_candles(n=100, seed=2)
        assert not np.allclose(df1["close"], df2["close"])

    def test_ohlc_invariants_hold(self):
        df = make_candles(n=1000, vol=0.05, seed=3)
        assert (df["low"] <= df[["open", "close"]].min(axis=1) + 1e-12).all()
        assert (df["high"] >= df[["open", "close"]].max(axis=1) - 1e-12).all()
        assert (df["low"] <= df["high"]).all()

    def test_prices_and_volumes_positive(self):
        df = make_candles(n=100)
        assert (df[["open", "high", "low", "close"]] > 0).all().all()
        assert (df["volume"] > 0).all()

    def test_positive_drift_produces_growth(self):
        df = make_candles(n=2000, drift=0.001, vol=0.005, seed=11)
        assert df["close"].iloc[-1] > df["close"].iloc[0]

    def test_negative_drift_produces_decline(self):
        df = make_candles(n=2000, drift=-0.001, vol=0.005, seed=11)
        assert df["close"].iloc[-1] < df["close"].iloc[0]

    def test_zero_vol_produces_flat_series(self):
        df = make_candles(n=50, vol=0.0, drift=0.0)
        assert np.allclose(df["close"], df["close"].iloc[0])

    def test_timestamps_evenly_spaced(self):
        df = make_candles(n=10)
        diffs = df["timestamp"].diff().dropna()
        assert (diffs == diffs.iloc[0]).all()

    def test_invalid_arguments_raise(self):
        with pytest.raises(ValueError):
            make_candles(n=0)
        with pytest.raises(ValueError):
            make_candles(n=10, vol=-0.1)
