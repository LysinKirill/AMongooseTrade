"""Validation splits for time series data.

Unlike i.i.d. data, temporal rows must never be shuffled across train/val/test
boundaries: overlapping windows from the same price history are near-duplicates,
so a random split leaks the answer into the test set. All splits here are
contiguous in time and ordered train -> val -> test.

The v2 functions (chronological_split, walk_forward_windows, purged_kfold)
work on timestamped rows and account for the label horizon: with triple-barrier
labels the target of row t is computed from candles up to t + horizon, so a
train row whose label interval reaches into val/test leaks the answer (doc 05).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ChronologicalSlices:
    """Contiguous row ranges [start, stop) for each split of a row-indexed
    time series, ordered in time: train, then val, then test."""

    train: tuple[int, int]
    val: tuple[int, int]
    test: tuple[int, int]


def chronological_window_slices(
    n_rows: int,
    seq_length: int,
    train_frac: float = 0.7,
    val_frac: float = 0.1,
) -> ChronologicalSlices:
    """Split n_rows of a time series into contiguous train/val/test ranges.

    Every sliding-window example built inside a slice touches only rows of its
    own slice: a window of seq_length rows plus its target row fits entirely
    within the slice, so no window crosses a split boundary and no target row
    is shared between splits.

    :param n_rows: total number of rows in the (already ordered) series.
    :param seq_length: number of rows consumed by one input window.
    :param train_frac: fraction of rows for training.
    :param val_frac: fraction of rows for validation; the rest goes to test.
    """
    if n_rows <= 0:
        raise ValueError(f"n_rows must be positive, got {n_rows}")
    if seq_length < 1:
        raise ValueError(f"seq_length must be >= 1, got {seq_length}")
    if not 0.0 < train_frac < 1.0 or not 0.0 <= val_frac < 1.0:
        raise ValueError(f"fractions must satisfy 0 < train_frac < 1, 0 <= val_frac < 1; got train_frac={train_frac}, val_frac={val_frac}")
    if train_frac + val_frac >= 1.0:
        raise ValueError(f"train_frac + val_frac must be < 1; got {train_frac + val_frac}")

    train_stop = int(train_frac * n_rows)
    val_size = int(val_frac * n_rows)
    val_stop = train_stop + val_size

    slices = ChronologicalSlices(
        train=(0, train_stop),
        val=(train_stop, val_stop),
        test=(val_stop, n_rows),
    )

    smallest = min(
        slices.train[1] - slices.train[0],
        slices.val[1] - slices.val[0],
        slices.test[1] - slices.test[0],
    )
    if smallest <= seq_length:
        raise ValueError(
            f"Not enough rows for a chronological split: n_rows={n_rows}, "
            f"seq_length={seq_length} yields a slice of {smallest} rows "
            f"(need more than seq_length rows in every slice)"
        )

    return slices


@dataclass(frozen=True)
class Split:
    """Positional row indices (into the sorted input df) for one split.

    `val` is None for splits without a separate validation segment
    (purged k-fold folds early-stop on their own inner criteria).
    """

    train: np.ndarray
    val: np.ndarray | None
    test: np.ndarray


def _positional_timestamps(df: pd.DataFrame) -> np.ndarray:
    """Validated 'timestamp' column as a positional numpy datetime array."""
    if 'timestamp' not in df.columns:
        raise ValueError("df must have a 'timestamp' column")
    ts = pd.to_datetime(df['timestamp'])
    if len(df) and not ts.is_monotonic_increasing:
        raise ValueError("df must be sorted by timestamp")
    return ts.to_numpy()


def chronological_split(
    df: pd.DataFrame,
    train_size: float = 0.7,
    val_size: float = 0.15,
) -> Split:
    """Split timestamped rows into contiguous train/val/test by unique time.

    Boundaries fall between distinct timestamps, so rows sharing a timestamp
    always land in the same segment (no intra-timestamp leakage).

    :param train_size: fraction of unique timestamps for train.
    :param val_size: fraction of unique timestamps for val; the rest is test.
    """
    if not 0.0 < train_size < 1.0 or not 0.0 < val_size < 1.0:
        raise ValueError(
            f"sizes must be in (0, 1); got train_size={train_size}, val_size={val_size}")
    if train_size + val_size >= 1.0:
        raise ValueError(f"train_size + val_size must be < 1; got {train_size + val_size}")

    ts = _positional_timestamps(df)
    unique = pd.DatetimeIndex(ts).unique()  # sorted
    train_end = unique[int(len(unique) * train_size)]
    val_end = unique[int(len(unique) * (train_size + val_size))]

    train = np.flatnonzero(ts < train_end)
    val = np.flatnonzero((ts >= train_end) & (ts < val_end))
    test = np.flatnonzero(ts >= val_end)
    return Split(train=train, val=val, test=test)


def walk_forward_windows(
    df: pd.DataFrame,
    train_window_days: int,
    val_window_days: int,
    test_window_days: int,
    step_days: int,
    label_horizon_hours: int = 0,
) -> list[Split]:
    """Rolling train/val/test windows over timestamped rows (doc 05).

    Window k: train [t0 + k*step, t0 + k*step + train),
              val continues for val_window_days,
              test continues for test_window_days.
    Only windows whose full test span fits into the data are returned.

    :param label_horizon_hours: if > 0, train rows closer than this horizon to
        the val boundary are dropped (purge): their triple-barrier label is
        computed from candles inside val/test.
    """
    for name, value in (('train_window_days', train_window_days),
                        ('val_window_days', val_window_days),
                        ('test_window_days', test_window_days),
                        ('step_days', step_days)):
        if value < 1:
            raise ValueError(f"{name} must be >= 1, got {value}")
    if label_horizon_hours < 0:
        raise ValueError(f"label_horizon_hours must be >= 0, got {label_horizon_hours}")

    ts = _positional_timestamps(df)
    if len(ts) == 0:
        return []
    t0 = ts[0]
    t_end = ts[-1]
    step = pd.Timedelta(days=step_days)
    horizon = pd.Timedelta(hours=label_horizon_hours)

    windows = []
    k = 0
    while True:
        train_start = t0 + step * k
        val_start = train_start + pd.Timedelta(days=train_window_days)
        test_start = val_start + pd.Timedelta(days=val_window_days)
        test_end = test_start + pd.Timedelta(days=test_window_days)
        if test_end > t_end:
            break

        train_mask = (ts >= train_start) & (ts < val_start)
        if label_horizon_hours > 0:
            train_mask &= ts < val_start - horizon
        windows.append(Split(
            train=np.flatnonzero(train_mask),
            val=np.flatnonzero((ts >= val_start) & (ts < test_start)),
            test=np.flatnonzero((ts >= test_start) & (ts < test_end)),
        ))
        k += 1
    return windows


def purged_kfold(
    df: pd.DataFrame,
    n_splits: int,
    embargo_hours: int,
    label_horizon_hours: int = 0,
) -> list[Split]:
    """Purged k-fold over contiguous time blocks with embargo (doc 05).

    Folds are contiguous blocks of unique timestamps (never shuffled). For each
    fold as test, train drops:
    - purged rows whose label interval [t, t + label_horizon_hours) intersects
      the test interval;
    - embargoed rows within `embargo_hours` after the test block end
      (guards serial correlation of features across the boundary).
    Use embargo_hours >= label_horizon_hours.

    :param val: always None - k-fold has no separate validation segment.
    """
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits}")
    if embargo_hours < 0 or label_horizon_hours < 0:
        raise ValueError("embargo_hours and label_horizon_hours must be >= 0")

    ts = _positional_timestamps(df)
    if len(ts) == 0:
        return []
    unique = pd.DatetimeIndex(ts).unique()  # sorted
    blocks = np.array_split(np.arange(len(unique)), n_splits)
    embargo = pd.Timedelta(hours=embargo_hours)
    horizon = pd.Timedelta(hours=label_horizon_hours)

    folds = []
    for block in blocks:
        if len(block) == 0:
            continue
        test_first = unique[block[0]]
        test_last = unique[block[-1]]
        test = np.flatnonzero((ts >= test_first) & (ts <= test_last))
        purge_mask = (ts <= test_last) & (ts + horizon > test_first)
        embargo_mask = (ts > test_last) & (ts < test_last + embargo)
        train = np.flatnonzero(~(purge_mask | embargo_mask) & ~((ts >= test_first) & (ts <= test_last)))
        folds.append(Split(train=train, val=None, test=test))
    return folds
