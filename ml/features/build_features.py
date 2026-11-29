"""Feature engineering over closed hourly candles.

Pure functions: candles DataFrame in, feature DataFrame out. No database, no
network, no side effects. The same function is used at training time and at
inference time (ModelRuntime) - duplicating this logic elsewhere is
prohibited (that is how the legacy preprocessing drifted apart, see A2.4).

Discipline (ml/docs/06):
- features at moment t use only candles with timestamp <= t (the input is
  assumed to contain only closed candles);
- no raw prices - returns, ratios, z-scores, range positions only;
- windows are counted in candles (one candle ~= one trading hour on MOEX),
  so nights/weekends inside a window do not stretch it.
"""

import numpy as np
import pandas as pd

from ml.features.registry import FEATURE_LIST

REQUIRED_COLUMNS = ('timestamp', 'open', 'high', 'low', 'close', 'volume')

# rolling window sizes used across groups, in candles
_MSK_SESSION_CLOSE_UTC = 15 + 50 / 60  # 18:50 MSK = 15:50 UTC


def build_features(candles: pd.DataFrame) -> pd.DataFrame:
    """Compute the versioned feature set for a candle series.

    Returns a DataFrame [timestamp, *FEATURE_LIST]. Early rows whose rolling
    windows are not yet full contain NaN (the model stack handles them;
    the training pipeline drops warm-up rows).
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in candles.columns]
    if missing:
        raise ValueError(f"candles is missing required columns: {missing}")
    if candles.empty:
        raise ValueError("candles must not be empty")

    df = candles[list(REQUIRED_COLUMNS)].sort_values('timestamp').reset_index(drop=True)
    close = df['close'].astype(float)
    high = df['high'].astype(float)
    low = df['low'].astype(float)
    open_ = df['open'].astype(float)
    volume = df['volume'].astype(float)

    log_ret_1 = np.log(close / close.shift(1))

    parts = {'timestamp': df['timestamp']}
    parts.update(_returns_momentum(close, log_ret_1))
    parts.update(_volatility(high, low, close, log_ret_1))
    parts.update(_volume(volume, log_ret_1))
    parts.update(_microstructure(open_, high, low, close))
    parts.update(_session(df['timestamp']))
    parts.update(_gaps(open_, high, low, close))
    out = pd.DataFrame(parts)

    ordered = out[['timestamp'] + FEATURE_LIST]
    if list(ordered.columns) != ['timestamp'] + FEATURE_LIST:
        raise AssertionError("feature columns diverge from registry FEATURE_LIST")
    return ordered


def _returns_momentum(close: pd.Series, log_ret_1: pd.Series) -> dict[str, pd.Series]:
    feats = {}
    for n in (1, 4, 12, 24, 48):
        feats[f'log_ret_{n}'] = log_ret_1.rolling(n).sum() if n > 1 else log_ret_1
    for n in (12, 24, 48, 72):
        feats[f'momentum_{n}'] = close / close.shift(n) - 1
    for n in (12, 24, 72):
        win_min = close.rolling(n).min()
        win_max = close.rolling(n).max()
        span = (win_max - win_min).replace(0.0, np.nan)
        feats[f'range_position_{n}'] = (close - win_min) / span
    return feats


def _volatility(high, low, close, log_ret_1) -> dict[str, pd.Series]:
    feats = {}
    for n in (12, 24, 72):
        feats[f'realized_vol_{n}'] = log_ret_1.rolling(n).std(ddof=0)
        avg_range = (high - low).rolling(n).mean()
        feats[f'atr_pct_{n}'] = avg_range / close
    feats['vol_ratio_12_72'] = feats['realized_vol_12'] / feats['realized_vol_72']
    return feats


def _volume(volume: pd.Series, log_ret_1: pd.Series) -> dict[str, pd.Series]:
    feats = {}
    for n in (24, 72):
        median = volume.rolling(n).median()
        feats[f'rel_volume_{n}'] = volume / median.replace(0.0, np.nan)
    direction = np.sign(log_ret_1)
    feats['volume_direction_corr_24'] = direction.rolling(24).corr(volume)
    # recent 6-candle traded volume vs its fair 6-candle share of the 24h flow
    recent = volume.rolling(6).sum()
    fair = volume.rolling(24).mean() * 6
    feats['volume_burst_6'] = recent / fair.replace(0.0, np.nan)
    return feats


def _microstructure(open_, high, low, close) -> dict[str, pd.Series]:
    range_ = (high - low).replace(0.0, np.nan)
    body = (close - open_).abs()
    body_ratio = body / range_
    close_pos = (close - low) / range_
    # flat candle (high == low): no body, close is trivially "in the middle"
    flat = range_.isna()
    body_ratio[flat] = 0.0
    close_pos[flat] = 0.5
    feats = {
        'body_range_ratio': body_ratio,
        'close_position_in_range': close_pos,
    }
    feats['body_range_mean_24'] = feats['body_range_ratio'].rolling(24).mean()
    up = (close > close.shift(1)).astype(float)
    for n in (24, 72):
        feats[f'up_fraction_{n}'] = up.rolling(n).mean()
    return feats


def _session(timestamps: pd.Series) -> dict[str, pd.Series]:
    ts = pd.to_datetime(timestamps)
    frac_hour = ts.dt.hour + ts.dt.minute / 60.0
    angle = 2 * np.pi * frac_hour / 24.0
    feats = {
        'hour_sin': np.sin(angle),
        'hour_cos': np.cos(angle),
        'day_of_week': ts.dt.dayofweek.astype(float),
        'hours_to_session_close': (_MSK_SESSION_CLOSE_UTC - frac_hour).clip(lower=0.0),
        # main session opens 10:00 MSK = 07:00 UTC
        'is_session_open_hour': (ts.dt.hour == 7).astype(float),
    }
    return feats


def _gaps(open_, high, low, close) -> dict[str, pd.Series]:
    prev_close = close.shift(1)
    gap_pct = open_ / prev_close - 1
    # a gap is "filled" when the same candle's range reaches back to the
    # previous close
    filled_up = (gap_pct > 0) & (low <= prev_close)
    filled_down = (gap_pct < 0) & (high >= prev_close)
    gap_filled = (filled_up | filled_down).astype(float)
    gap_filled[gap_pct.isna()] = np.nan
    return {'gap_pct': gap_pct, 'gap_filled': gap_filled}
