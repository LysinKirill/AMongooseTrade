"""Shared preprocessing primitives for training, inference and backtesting.

This module is the single source of truth for turning raw close prices into
model inputs and back. TrainingPipeline, StockTrader, ModelExecutionService
and the backtest runners all go through it, so their preprocessing cannot
drift apart (which previously happened with the OHLCV-era 5-column
inverse_transform hack).
"""

import numpy as np


class Normalizer:
    """Min-max normalizer mapping feature columns into the [-1, 1] range.

    Fit once on training data; the fitted mins/maxs are persisted with the
    model and restored for inference.
    """

    def __init__(self,
                 mins: np.ndarray | list[float] | None = None,
                 maxs: np.ndarray | list[float] | None = None):
        self.mins = np.asarray(mins, dtype=np.float64) if mins is not None else None
        self.maxs = np.asarray(maxs, dtype=np.float64) if maxs is not None else None

    def fit_transform(self, x) -> np.ndarray:
        """Normalize multiple features to [-1, 1] range"""
        self.mins = np.min(x, axis=0)
        self.maxs = np.max(x, axis=0)
        normalized_x = 2 * (x - self.mins) / (self.maxs - self.mins) - 1
        return normalized_x

    def transform(self, x) -> np.ndarray:
        if self.mins is None or self.maxs is None:
            raise ValueError("Normalizer is not fitted: pass mins/maxs from the model config first")
        return 2 * (x - self.mins) / (self.maxs - self.mins) - 1

    def inverse_transform(self, x) -> np.ndarray:
        if self.mins is None or self.maxs is None:
            raise ValueError("Normalizer is not fitted: pass mins/maxs from the model config first")
        return (x + 1) / 2 * (self.maxs - self.mins) + self.mins


class PriceSequenceEncoder:
    """Encodes a window of close prices into a model-ready sequence and
    decodes raw model output back into price space.

    The normalizer is expected to be fitted on a single feature (the close
    price), matching the current StockPriceLstm input layout (1, lookback, 1).
    """

    def __init__(self, normalizer: Normalizer):
        self.normalizer = normalizer

    def encode(self, closes) -> np.ndarray:
        """Close prices of one window -> array of shape (1, len(closes), 1)."""
        features = np.asarray(closes, dtype=np.float64).reshape(-1, 1)
        return self.normalizer.transform(features).reshape(1, -1, 1)

    def decode(self, raw: float) -> float:
        """Raw (normalized-space) scalar prediction -> price."""
        return float(self.normalizer.inverse_transform(np.array([[raw]]))[0][0])
