import pytest

from ml.validation.splits import chronological_window_slices


@pytest.mark.unit
class TestChronologicalWindowSlices:
    def test_contiguous_non_overlapping_full_coverage(self):
        s = chronological_window_slices(n_rows=1000, seq_length=16)
        assert s.train == (0, 700)
        assert s.val == (700, 800)
        assert s.test == (800, 1000)
        # ordered in time, contiguous, no gaps, no overlaps
        assert s.train[1] == s.val[0]
        assert s.val[1] == s.test[0]

    def test_slices_longer_than_seq_length(self):
        s = chronological_window_slices(n_rows=1000, seq_length=16)
        for lo, hi in (s.train, s.val, s.test):
            assert hi - lo > 16

    def test_windows_never_cross_boundaries(self):
        # A window dataset built on a slice [lo, hi) touches rows only within
        # [lo, hi): max touched row is hi-1 (window i = len-sqlen-1 uses rows
        # up to i + sqlen = len-1). Verify on a synthetic window builder.
        seq_length = 16
        s = chronological_window_slices(n_rows=500, seq_length=seq_length)

        def touched_rows(lo, hi):
            n_windows = (hi - lo) - seq_length
            rows = set()
            for i in range(n_windows):
                rows.update(range(lo + i, lo + i + seq_length + 1))  # + target row
            return rows

        train_rows = touched_rows(*s.train)
        val_rows = touched_rows(*s.val)
        test_rows = touched_rows(*s.test)
        assert train_rows.isdisjoint(val_rows)
        assert val_rows.isdisjoint(test_rows)
        assert train_rows.isdisjoint(test_rows)

    def test_test_fraction_default_20_percent(self):
        s = chronological_window_slices(n_rows=10000, seq_length=32)
        assert (s.test[1] - s.test[0]) == 2000

    def test_invalid_inputs_raise(self):
        with pytest.raises(ValueError):
            chronological_window_slices(n_rows=0, seq_length=16)
        with pytest.raises(ValueError):
            chronological_window_slices(n_rows=100, seq_length=0)
        with pytest.raises(ValueError):
            chronological_window_slices(n_rows=100, seq_length=16, train_frac=1.0)
        with pytest.raises(ValueError):
            chronological_window_slices(n_rows=100, seq_length=16, train_frac=0.9, val_frac=0.2)
        # too few rows to populate every slice beyond seq_length
        with pytest.raises(ValueError):
            chronological_window_slices(n_rows=50, seq_length=40)


# --- v2 timestamp-based splits (doc 05) ---

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from ml.validation.splits import (
    Split,
    chronological_split,
    purged_kfold,
    walk_forward_windows,
)


def hourly_df(days: int, start: datetime | None = None) -> pd.DataFrame:
    """Continuous hourly rows over `days` days."""
    start = start or datetime(2024, 1, 1)
    ts = pd.date_range(start, periods=days * 24, freq='h')
    return pd.DataFrame({'timestamp': ts, 'value': np.arange(len(ts), dtype=float)})


def ts_of(df: pd.DataFrame, idx: np.ndarray) -> pd.Series:
    return df['timestamp'].iloc[idx].reset_index(drop=True)


@pytest.mark.unit
class TestChronologicalSplit:
    def test_segments_ordered_and_disjoint(self):
        df = hourly_df(100)
        s = chronological_split(df, train_size=0.7, val_size=0.15)
        assert len(s.train) + len(s.val) + len(s.test) == len(df)
        # every train row precedes every val row precedes every test row
        assert ts_of(df, s.train).max() < ts_of(df, s.val).min()
        assert ts_of(df, s.val).max() < ts_of(df, s.test).min()
        # exact counts: 7000 unique timestamps, 70/15/15 split
        assert (len(s.train), len(s.val), len(s.test)) == (1680, 360, 360)

    def test_same_timestamp_never_split(self):
        # duplicated timestamp at the train/val boundary must not be split
        df = hourly_df(10)
        dup = df.iloc[[100]].copy()  # ts of row 100, inside the series
        df = pd.concat([df.iloc[:100], dup, dup, df.iloc[100:]], ignore_index=True)
        df = df.sort_values('timestamp').reset_index(drop=True)
        s = chronological_split(df, train_size=0.5, val_size=0.25)
        rows_with_that_ts = np.flatnonzero(
            df['timestamp'] == df['timestamp'].iloc[100])
        seg = (set(s.train) | set(s.val) | set(s.test))
        assert set(rows_with_that_ts) <= seg  # all rows present...
        owners = [seg_id for seg_id, idx in
                  (('train', s.train), ('val', s.val), ('test', s.test))
                  if set(rows_with_that_ts) <= set(idx)]
        assert len(owners) == 1  # ...in exactly one segment

    def test_unsorted_raises(self):
        df = hourly_df(5).iloc[::-1].reset_index(drop=True)
        with pytest.raises(ValueError, match='sorted'):
            chronological_split(df)

    def test_invalid_sizes_raise(self):
        df = hourly_df(10)
        with pytest.raises(ValueError):
            chronological_split(df, train_size=0.9, val_size=0.2)
        with pytest.raises(ValueError):
            chronological_split(df, train_size=1.0, val_size=0.0)


@pytest.mark.unit
class TestWalkForwardWindows:
    def test_windows_count_and_step(self):
        # 100 days, train/val/test = 50/10/10, step 10:
        # test_end for window k is t0 + 70 + 10k days <= t0 + 99d23h -> k = 0..2
        df = hourly_df(100)
        windows = walk_forward_windows(df, 50, 10, 10, step_days=10)
        assert len(windows) == 3
        t0 = df['timestamp'].iloc[0]
        for k, w in enumerate(windows):
            test_start = t0 + timedelta(days=60 + 10 * k)
            assert df['timestamp'].iloc[w.test[0]] == test_start
            assert df['timestamp'].iloc[w.test[-1]] < test_start + timedelta(days=10)

    def test_segments_disjoint_within_window(self):
        df = hourly_df(120)
        windows = walk_forward_windows(df, 40, 20, 20, step_days=20)
        assert len(windows) > 1
        for w in windows:
            assert set(w.train).isdisjoint(w.val)
            assert set(w.val).isdisjoint(w.test)
            assert set(w.train).isdisjoint(w.test)
            # ordered in time
            assert ts_of(df, w.train).max() < ts_of(df, w.val).min()
            assert ts_of(df, w.val).max() < ts_of(df, w.test).min()

    def test_purge_drops_train_rows_near_val_boundary(self):
        df = hourly_df(100)
        clean = walk_forward_windows(df, 50, 10, 10, step_days=10)
        purged = walk_forward_windows(df, 50, 10, 10, step_days=10,
                                      label_horizon_hours=48)
        assert len(clean) == len(purged)
        for w_clean, w_purged in zip(clean, purged):
            assert set(w_purged.train) <= set(w_clean.train)
            # no train row within 48h before the val boundary
            t0 = df['timestamp'].iloc[0]
            val_start = w_clean.val[0]
            val_start_ts = df['timestamp'].iloc[val_start]
            assert (ts_of(df, w_purged.train) <= val_start_ts - timedelta(hours=48)).all()
            # val and test are untouched by the purge
            assert np.array_equal(w_purged.val, w_clean.val)
            assert np.array_equal(w_purged.test, w_clean.test)

    def test_insufficient_data_returns_empty(self):
        df = hourly_df(20)
        assert walk_forward_windows(df, 30, 10, 10, step_days=10) == []

    def test_invalid_windows_raise(self):
        df = hourly_df(100)
        with pytest.raises(ValueError):
            walk_forward_windows(df, 0, 10, 10, step_days=10)
        with pytest.raises(ValueError):
            walk_forward_windows(df, 50, 10, 10, step_days=0)


@pytest.mark.unit
class TestPurgedKFold:
    def test_every_row_in_exactly_one_test_fold(self):
        df = hourly_df(90)
        folds = purged_kfold(df, n_splits=5, embargo_hours=0)
        assert len(folds) == 5
        all_test = np.concatenate([f.test for f in folds])
        assert len(all_test) == len(df)
        assert len(np.unique(all_test)) == len(df)

    def test_train_never_overlaps_test_timestamps(self):
        df = hourly_df(90)
        for fold in purged_kfold(df, n_splits=4, embargo_hours=0):
            test_ts = set(df['timestamp'].iloc[fold.test])
            train_ts = set(df['timestamp'].iloc[fold.train])
            assert test_ts.isdisjoint(train_ts)

    def test_purge_removes_label_leakage(self):
        # with label horizon h, no surviving train row may have its label
        # interval [t, t+h) intersect the test interval
        df = hourly_df(90)
        horizon = pd.Timedelta(hours=48)
        for fold in purged_kfold(df, n_splits=4, embargo_hours=0,
                                 label_horizon_hours=48):
            test_first = df['timestamp'].iloc[fold.test].min()
            test_last = df['timestamp'].iloc[fold.test].max()
            train_ts = df['timestamp'].iloc[fold.train]
            before = train_ts[train_ts < test_first]
            assert (before + horizon <= test_first).all()

    def test_embargo_drops_rows_after_test(self):
        df = hourly_df(90)
        for fold in purged_kfold(df, n_splits=4, embargo_hours=24):
            test_last = df['timestamp'].iloc[fold.test].max()
            train_ts = df['timestamp'].iloc[fold.train]
            after = train_ts[train_ts > test_last]
            assert (after >= test_last + pd.Timedelta(hours=24)).all()

    def test_val_is_none_and_unsorted_raises(self):
        df = hourly_df(90)
        folds = purged_kfold(df, n_splits=3, embargo_hours=6)
        assert all(f.val is None for f in folds)
        shuffled = df.iloc[::-1].reset_index(drop=True)
        with pytest.raises(ValueError, match='sorted'):
            purged_kfold(shuffled, n_splits=3, embargo_hours=6)
        with pytest.raises(ValueError, match='n_splits'):
            purged_kfold(df, n_splits=1, embargo_hours=6)
