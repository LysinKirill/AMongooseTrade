"""Deterministic synthetic OHLCV candle generator for tests.

Produces pandas DataFrames with the same column layout as the candles stored
by TradingDataService / CandleRepository (timestamp, open, high, low, close,
volume), so ML and backtest code can be exercised without the database or the
Tinkoff Invest API.
"""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

CANDLE_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]


def make_candles(
    n: int = 500,
    start: datetime | None = None,
    interval: timedelta = timedelta(hours=1),
    start_price: float = 100.0,
    drift: float = 0.0,
    vol: float = 0.01,
    seasonality_amplitude: float = 0.0,
    seasonality_period: int = 24,
    seed: int | None = 42,
) -> pd.DataFrame:
    """Generate a deterministic OHLCV series.

    Log-returns follow `drift + vol * noise + seasonality`, so tests can build
    trending (drift != 0), falling (drift < 0) and sideways (drift == 0, small
    vol) markets, plus intraday periodicity via seasonality_amplitude.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if vol < 0:
        raise ValueError(f"vol must be >= 0, got {vol}")

    if start is None:
        start = datetime(2024, 1, 1, 7, 0, 0, tzinfo=timezone.utc)

    rng = np.random.default_rng(seed)
    steps = np.arange(n)
    noise = rng.normal(0.0, vol, size=n)
    seasonality = (
        seasonality_amplitude * np.sin(2 * np.pi * steps / seasonality_period)
        if seasonality_amplitude != 0.0
        else 0.0
    )
    log_returns = drift + noise + seasonality

    close = start_price * np.exp(np.cumsum(log_returns))
    open_ = np.concatenate([[start_price], close[:-1]])

    # Intra-candle range: proportional to |log-return| plus a small floor,
    # symmetric around the body so OHLC invariants always hold.
    range_pct = np.abs(log_returns) + rng.uniform(0.0, 0.002, size=n)
    high = np.maximum(open_, close) * (1 + range_pct / 2)
    low = np.minimum(open_, close) * (1 - range_pct / 2)

    volume = rng.lognormal(mean=11.0, sigma=0.5, size=n).astype(np.float64)

    timestamps = [start + interval * i for i in range(n)]
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        },
        columns=CANDLE_COLUMNS,
    )
