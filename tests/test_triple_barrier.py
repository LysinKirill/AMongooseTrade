"""Unit tests for triple-barrier target labeling."""

from datetime import datetime, timedelta

import pandas as pd
import pytest

from ml.labels import (
    LABEL_LOWER,
    LABEL_TIME,
    LABEL_UPPER,
    label_triple_barrier,
)
from tests.fixtures.candle_factory import make_candles


def flat_closes(prices: list[float], start: datetime | None = None) -> pd.DataFrame:
    """Hand-made candles: open=close=price, high/low straddle it by 0.05%.

    Highs/lows hug the close tightly so that only deliberately oversized
    moves (a separate injected candle) can touch a barrier.
    """
    start = start or datetime(2024, 1, 2, 7, 0)
    rows = []
    for i, p in enumerate(prices):
        rows.append({
            'timestamp': start + timedelta(hours=i),
            'open': p, 'high': p * 1.0005, 'low': p * 0.9995, 'close': p,
        })
    return pd.DataFrame(rows)


def inject_spike(candles: pd.DataFrame, index: int, direction: str, pct: float) -> pd.DataFrame:
    """Replace candle at index with one whose high/low pierces the barrier
    measured from the PREVIOUS close."""
    out = candles.copy()
    entry = out.loc[index - 1, 'close']
    if direction == 'upper':
        out.loc[index, 'high'] = entry * (1 + pct) * 1.01
        out.loc[index, 'low'] = entry * 0.9995
        out.loc[index, 'close'] = entry * (1 + pct) * 1.005
    else:
        out.loc[index, 'low'] = entry * (1 - pct) * 0.99
        out.loc[index, 'high'] = entry * 1.0005
        out.loc[index, 'close'] = entry * (1 - pct) * 0.995
    return out


@pytest.mark.unit
class TestTripleBarrier:
    def test_rising_series_hits_upper(self):
        # steady ~2%/hour growth; the 3% barrier is hit within the window
        # (the factory's intra-candle range is ~|return|/2 = 1%, safely below it)
        candles = make_candles(n=100, drift=0.02, vol=0.0, seed=1)
        labels = label_triple_barrier(candles, horizon_hours=8, barrier_pct=0.03)
        assert (labels['label'] == LABEL_UPPER).all()

    def test_falling_series_hits_lower(self):
        candles = make_candles(n=100, drift=-0.02, vol=0.0, seed=1)
        labels = label_triple_barrier(candles, horizon_hours=8, barrier_pct=0.03)
        assert (labels['label'] == LABEL_LOWER).all()

    def test_sideways_series_hits_time(self):
        # vol too small to reach the 2% barrier within 6 hours
        candles = make_candles(n=100, drift=0.0, vol=0.001, seed=7)
        labels = label_triple_barrier(candles, horizon_hours=6, barrier_pct=0.02)
        assert (labels['label'] == LABEL_TIME).all()

    def test_explicit_upper_and_lower_hits(self):
        # flat around 100; candle 5 spikes +3% -> row 4 labels 'upper';
        # candle 10 dips -3% -> row 9 labels 'lower'
        prices = [100.0] * 14
        candles = inject_spike(flat_closes(prices), 5, 'upper', 0.03)
        candles = inject_spike(candles, 10, 'lower', 0.03)
        labels = label_triple_barrier(candles, horizon_hours=4, barrier_pct=0.02)

        by_ts = dict(zip(labels['timestamp'], labels['label']))
        assert by_ts[candles.loc[4, 'timestamp']] == LABEL_UPPER
        assert by_ts[candles.loc[9, 'timestamp']] == LABEL_LOWER
        # untouched rows are 'time'
        assert by_ts[candles.loc[0, 'timestamp']] == LABEL_TIME

    def test_horizon_boundary_is_inclusive(self):
        # the barrier is hit exactly at t + horizon -> still 'upper';
        # later rows lack a full window and are dropped
        prices = [100.0, 100.0, 100.0, 103.5]
        candles = inject_spike(flat_closes(prices), 3, 'upper', 0.03)
        labels = label_triple_barrier(candles, horizon_hours=3, barrier_pct=0.02)
        assert labels['label'].tolist() == [LABEL_UPPER]

    def test_horizon_limits_the_window(self):
        # the spike happens 5 hours after rows 0/1 but the horizon is 3:
        # for them it must be 'time', not 'upper'
        prices = [100.0] * 6
        candles = inject_spike(flat_closes(prices), 5, 'upper', 0.03)
        labels = label_triple_barrier(candles, horizon_hours=3, barrier_pct=0.02)
        assert labels.loc[0, 'label'] == LABEL_TIME
        assert labels.loc[1, 'label'] == LABEL_TIME

    def test_gap_inside_window_is_time_based_not_bar_based(self):
        # candle t+5 lands at t+2 hours in wall time (one hour missing before
        # it); with horizon 3h it is still inside the window -> 'upper'
        candles = flat_closes([100.0, 100.0, 100.0, 100.0])
        late = {'timestamp': datetime(2024, 1, 2, 10, 0), 'open': 100.0,
                'high': 103.6, 'low': 99.95, 'close': 103.5}
        gapped = pd.concat([candles.iloc[[0, 1]], pd.DataFrame([late])], ignore_index=True)
        labels = label_triple_barrier(gapped, horizon_hours=3, barrier_pct=0.02)
        # row 0: window (07:00, 10:00] includes the 10:00 spike despite the gap
        assert labels.loc[0, 'label'] == LABEL_UPPER

    def test_tail_without_full_window_is_dropped(self):
        candles = flat_closes([100.0] * 10)
        labels = label_triple_barrier(candles, horizon_hours=4, barrier_pct=0.02)
        # rows 6..9 lack a full 4h window
        assert len(labels) == 6
        assert labels['timestamp'].tolist() == candles['timestamp'].tolist()[:6]

    def test_unsorted_input_is_sorted(self):
        candles = flat_closes([100.0, 100.0, 100.0, 103.5])
        candles = inject_spike(candles, 3, 'upper', 0.03)
        shuffled = candles.iloc[::-1].reset_index(drop=True)
        labels = label_triple_barrier(shuffled, horizon_hours=3, barrier_pct=0.02)
        assert labels['label'].tolist() == [LABEL_UPPER]

    def test_no_lookbehind_entry_is_close_of_t(self):
        # entry is close(t): a crash BEFORE t must not turn rows after it
        # into 'lower' - for them the series is flat and stays within barriers
        prices = [200.0, 150.0] + [100.0] * 5
        candles = flat_closes(prices)
        labels = label_triple_barrier(candles, horizon_hours=4, barrier_pct=0.02)
        after_crash = labels[labels['timestamp'] >= candles.loc[2, 'timestamp']]
        assert (after_crash['label'] == LABEL_TIME).all()
        # row 0 legitimately sees the crash in its future window
        assert labels.loc[0, 'label'] == LABEL_LOWER

    def test_default_barrier_is_twice_commission(self):
        # barrier_pct omitted -> 2 * 0.005 = 1%; the +2% spike crosses it
        candles = inject_spike(flat_closes([100.0] * 4), 2, 'upper', 0.02)
        labels = label_triple_barrier(candles, horizon_hours=2, commission_pct=0.005)
        assert labels.loc[0, 'label'] == LABEL_UPPER

    def test_barrier_below_round_trip_cost_raises(self):
        candles = flat_closes([100.0, 100.0])
        with pytest.raises(ValueError, match='round-trip'):
            label_triple_barrier(candles, horizon_hours=2, barrier_pct=0.005,
                                 commission_pct=0.005)

    def test_missing_columns_raise(self):
        with pytest.raises(ValueError, match='missing required columns'):
            label_triple_barrier(pd.DataFrame({'timestamp': [1], 'close': [1.0]}),
                                 horizon_hours=1, barrier_pct=0.01)
