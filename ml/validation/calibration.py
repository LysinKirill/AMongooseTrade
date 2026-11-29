"""Isotonic probability calibration (doc 03 level 3, doc 05).

Trading decisions threshold P(upper barrier), which is only meaningful if
p̂ is a real probability. Raw GBDT outputs are not calibrated; the pipeline
fits this mapping on the walk-forward val segment (never on test) and stores
its (x, y) points in the model config for inference-time reuse.

A single scalar calibration of the 'upper' probability is enough here:
trading only consumes that one probability. The other two class columns are
left as the raw model outputs.
"""

import numpy as np
from sklearn.isotonic import IsotonicRegression


class IsotonicCalibration:
    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=float)
        if self.x.shape != self.y.shape or self.x.ndim != 1 or self.x.size == 0:
            raise ValueError("calibration points must be non-empty 1-D arrays of equal length")

    @classmethod
    def fit(cls, probabilities, outcomes) -> 'IsotonicCalibration':
        """Fit the monotone mapping p_raw -> p_calibrated on (val) data."""
        p = np.asarray(probabilities, dtype=float)
        y = np.asarray(outcomes).astype(float)
        if p.shape != y.shape or p.ndim != 1 or p.size == 0:
            raise ValueError("fit needs non-empty 1-D probabilities and outcomes of equal length")
        iso = IsotonicRegression(out_of_bounds='clip', y_min=0.0, y_max=1.0)
        iso.fit(p, y)
        return cls(iso.X_thresholds_, iso.y_thresholds_)

    def transform(self, probabilities) -> np.ndarray:
        p = np.asarray(probabilities, dtype=float)
        # piecewise-linear interpolation over the fitted thresholds
        return np.interp(p, self.x, self.y)

    def to_arrays(self) -> tuple[list[float], list[float]]:
        """Serializable form (stored in GbdtPostTrainConfigRecord)."""
        return self.x.tolist(), self.y.tolist()
