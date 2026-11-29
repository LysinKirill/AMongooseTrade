"""Evaluation metrics for model quality and strategy behavior (doc 05).

Two families:
- prediction quality: ic / rank_ic (correlation with realized returns),
  hit_rate (barrier precision), brier / logloss (probability calibration);
- strategy behavior: sharpe (annualized by the ACTUAL number of return
  periods per year, never calendar time), max_drawdown, turnover.

All functions are pure numpy/pandas: array-like in, float out. No scipy -
ranks come from pandas for correct tie handling.
"""

import numpy as np
import pandas as pd

_EPS = 1e-12


def _as_pair(pred, actual) -> tuple[np.ndarray, np.ndarray]:
    pred = np.asarray(pred, dtype=float)
    actual = np.asarray(actual, dtype=float)
    if pred.shape != actual.shape:
        raise ValueError(f"shape mismatch: pred {pred.shape} vs actual {actual.shape}")
    return pred, actual


def ic(pred, actual) -> float:
    """Pearson correlation between predictions and realized values."""
    pred, actual = _as_pair(pred, actual)
    if len(pred) < 2:
        raise ValueError("ic needs at least 2 observations")
    return float(np.corrcoef(pred, actual)[0, 1])


def rank_ic(pred, actual) -> float:
    """Spearman correlation: Pearson over ranks, robust to outliers."""
    pred, actual = _as_pair(pred, actual)
    if len(pred) < 2:
        raise ValueError("rank_ic needs at least 2 observations")
    pred_ranks = pd.Series(pred).rank().to_numpy()
    actual_ranks = pd.Series(actual).rank().to_numpy()
    return float(np.corrcoef(pred_ranks, actual_ranks)[0, 1])


def hit_rate(pred, actual, positive='upper') -> float:
    """Barrier precision: among rows predicted `positive`, the share whose
    actual outcome was `positive` (doc 05: "сработавших корректно").

    Compares class labels (strings), not floats. Returns NaN when nothing
    was predicted positive - "the model never trades" must be visible, not
    silently scored as 1.0.
    """
    pred = np.asarray(pred)
    actual = np.asarray(actual)
    if pred.shape != actual.shape:
        raise ValueError(f"shape mismatch: pred {pred.shape} vs actual {actual.shape}")
    mask = pred == positive
    if not mask.any():
        return float('nan')
    return float((actual[mask] == positive).mean())


def brier(probs, outcomes) -> float:
    """Mean squared error of binary probabilities: mean((p - y)^2)."""
    p, y = _as_pair(probs, outcomes)
    if ((y != 0) & (y != 1)).any():
        raise ValueError("outcomes must be 0/1")
    if ((p < 0.0) | (p > 1.0)).any():
        raise ValueError("probs must be in [0, 1]")
    return float(np.mean((p - y) ** 2))


def logloss(probs, outcomes) -> float:
    """Binary cross-entropy; probabilities are clipped to avoid log(0)."""
    p, y = _as_pair(probs, outcomes)
    if ((y != 0) & (y != 1)).any():
        raise ValueError("outcomes must be 0/1")
    if ((p < 0.0) | (p > 1.0)).any():
        raise ValueError("probs must be in [0, 1]")
    p = np.clip(p, _EPS, 1.0 - _EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def sharpe(returns, periods_per_year: float) -> float:
    """Annualized Sharpe: mean/std of per-period returns times sqrt(N).

    N is the number of return periods actually observed in a year
    (hourly MOEX candles: ~252*10.5; daily: 252) - never calendar time.
    A zero-variance series has no defined Sharpe: 0.0 if flat at zero,
    otherwise inf (consistent gains) / -inf (consistent losses).
    """
    r = np.asarray(returns, dtype=float)
    if r.size < 2:
        raise ValueError("sharpe needs at least 2 returns")
    # exact-constant check: float noise makes a "constant" series' std ~1e-19,
    # not 0.0, which would explode mean/std
    if np.all(r == r[0]):
        if r[0] == 0.0:
            return 0.0
        return float(np.inf if r[0] > 0 else -np.inf)
    std = r.std(ddof=0)
    if std == 0.0:
        if r.mean() == 0.0:
            return 0.0
        return float(np.inf if r.mean() > 0 else -np.inf)
    return float(r.mean() / std * np.sqrt(periods_per_year))


def max_drawdown(returns) -> float:
    """Largest peak-to-trough fall of the compounded equity, as a positive
    fraction (0.0 for a never-declining equity curve)."""
    r = np.asarray(returns, dtype=float)
    if r.size == 0:
        raise ValueError("max_drawdown needs at least 1 return")
    equity = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(equity)
    return float(np.max(1.0 - equity / peak))


def turnover(positions) -> float:
    """Average absolute position change per step (cost driver).

    Positions of 0 mean flat; +1/-1 fully long/short. A position held
    forever scores 0.0, flipping sign every step scores 2.0.
    """
    pos = np.asarray(positions, dtype=float)
    if pos.size == 0:
        raise ValueError("turnover needs at least 1 position")
    if pos.size == 1:
        return 0.0
    return float(np.abs(np.diff(pos)).mean())
