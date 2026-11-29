"""Triple-barrier target labeling (Lopez de Prado, Advances in Financial ML).

For every candle t three barriers are set around its close and the first one
touched within the horizon decides the class:

- upper: price rose by barrier_pct (take-profit) -> label 'upper'
- lower: price fell by barrier_pct (stop-loss)     -> label 'lower'
- time:  neither touched for horizon_hours         -> label 'time'

The model's job is to predict P(upper). The barrier must be at least twice
the round-trip costs, so the 'upper' class by construction only contains
moves that would have paid for the trade.

All functions here are pure: no database, no network. The labeling uses only
candles strictly AFTER t (the target is allowed to look into the future
relative to t - that is what a target is), but never at t itself or earlier.
"""

from datetime import timedelta

import pandas as pd

LABEL_UPPER = 'upper'
LABEL_LOWER = 'lower'
LABEL_TIME = 'time'

REQUIRED_COLUMNS = ('timestamp', 'high', 'low', 'close')


def label_triple_barrier(
        candles: pd.DataFrame,
        horizon_hours: float,
        barrier_pct: float | None = None,
        commission_pct: float = 0.0,
) -> pd.DataFrame:
    """Label candles with the first barrier touched within the horizon.

    Args:
        candles: DataFrame with columns timestamp/high/low/close, one row per
            closed candle, any order (sorted internally).
        horizon_hours: vertical barrier distance from t, in hours. The window
            is time-based: candles with timestamp in (t, t + horizon] are
            scanned, so gaps in the series shrink the number of scanned bars
            but never stretch the window.
        barrier_pct: relative distance of the upper/lower barriers from the
            entry close, e.g. 0.01 = 1%. Defaults to 2 * commission_pct.
        commission_pct: one-side commission fraction. The barrier must cover
            the round trip (>= 2 * commission_pct), otherwise an 'upper' hit
            could not have been profitable - such a call raises ValueError.

    Returns:
        DataFrame [timestamp, label] for candles whose full horizon window
        fits into the data (t + horizon <= last timestamp). The tail without
        a complete window is dropped, not labeled 'time', so the label set
        never contains "unknown future" samples.
    """
    _validate_inputs(candles, horizon_hours, barrier_pct, commission_pct)
    if barrier_pct is None:
        barrier_pct = 2 * commission_pct

    df = candles[list(REQUIRED_COLUMNS)].sort_values('timestamp').reset_index(drop=True)
    ts = pd.to_datetime(df['timestamp'])
    close = df['close'].to_numpy(dtype=float)
    high = df['high'].to_numpy(dtype=float)
    low = df['low'].to_numpy(dtype=float)

    last_ts = ts.iloc[-1]
    horizon = timedelta(hours=horizon_hours)

    rows = []
    for i in range(len(df)):
        t = ts.iloc[i]
        window_end = t + horizon
        if window_end > last_ts:
            break  # sorted by time: every later row also lacks a full window

        entry = close[i]
        upper_price = entry * (1 + barrier_pct)
        lower_price = entry * (1 - barrier_pct)

        label = LABEL_TIME
        for j in range(i + 1, len(df)):
            if ts.iloc[j] > window_end:
                break
            if low[j] <= lower_price:
                # both barriers in one candle is ambiguous (bar order inside
                # an hourly candle is unknown); resolve pessimistically
                label = LABEL_LOWER
                break
            if high[j] >= upper_price:
                label = LABEL_UPPER
                break
        rows.append((t, label))

    return pd.DataFrame(rows, columns=['timestamp', 'label'])


def _validate_inputs(
        candles: pd.DataFrame,
        horizon_hours: float,
        barrier_pct: float | None,
        commission_pct: float,
) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in candles.columns]
    if missing:
        raise ValueError(f"candles is missing required columns: {missing}")
    if candles.empty:
        raise ValueError("candles must not be empty")
    if horizon_hours <= 0:
        raise ValueError(f"horizon_hours must be positive, got {horizon_hours}")
    if commission_pct < 0:
        raise ValueError(f"commission_pct must be non-negative, got {commission_pct}")
    if barrier_pct is not None and barrier_pct <= 0:
        raise ValueError(f"barrier_pct must be positive, got {barrier_pct}")
    effective = 2 * commission_pct if barrier_pct is None else barrier_pct
    if effective < 2 * commission_pct:
        raise ValueError(
            f"barrier_pct ({effective}) is below the round-trip cost "
            f"(2 * commission_pct = {2 * commission_pct}): an 'upper' hit could "
            f"never pay for the trade")
