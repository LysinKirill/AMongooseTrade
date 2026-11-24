"""Validation splits for time series data.

Unlike i.i.d. data, temporal rows must never be shuffled across train/val/test
boundaries: overlapping windows from the same price history are near-duplicates,
so a random split leaks the answer into the test set. All splits here are
contiguous in time and ordered train -> val -> test.
"""

from dataclasses import dataclass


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

    # Sizes are computed independently (not as cumulative fractions) to avoid
    # float drift like int(0.8 * 1000) -> 799 from 0.7 + 0.1 != 0.8.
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
