"""GBDT (CatBoost) classifier over engineered features (doc 03, level 1).

Three-class classification of triple-barrier outcomes: lower / time / upper
(see ml/labels). Trees need no feature normalization, so unlike the LSTM path
there is no Normalizer here - features go in as produced by build_features.

Serialization is CatBoost's native 'cbm' format as bytes, stored in
models.model_bytes (same column as the LSTM state_dict, see ModelRepository).
"""

import os
import tempfile

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from app.domain.models.ml_model.configuration.pre_train.GbdtModelKindModel import GbdtModelKindModel

# deterministic column order of predict_proba, aligned with ml.labels
CLASS_LABELS = ('lower', 'time', 'upper')


class GbdtStockModel:
    def __init__(self, configuration: GbdtModelKindModel):
        self.configuration = configuration
        self.model = CatBoostClassifier(
            iterations=configuration.iterations,
            depth=configuration.depth,
            learning_rate=configuration.learning_rate,
            l2_leaf_reg=configuration.l2_leaf_reg,
            loss_function='MultiClass',
            random_seed=42,
            verbose=False,
            allow_writing_files=False,
        )

    def fit(self, features: pd.DataFrame, labels: np.ndarray) -> None:
        """Fit on a feature table (timestamp column dropped if present) with
        string labels among CLASS_LABELS (or integer indices into it)."""
        X = features.drop(columns=['timestamp'], errors='ignore')
        y = np.asarray(labels)
        if y.dtype.kind not in 'iu':
            unknown = set(y) - set(CLASS_LABELS)
            if unknown:
                raise ValueError(f"unknown labels: {sorted(unknown)}; expected {CLASS_LABELS}")
            y = np.array([CLASS_LABELS.index(v) for v in y])
        if (y < 0).any() or (y >= len(CLASS_LABELS)).any():
            raise ValueError(f"integer labels must be in [0, {len(CLASS_LABELS) - 1}]")
        self.model.fit(X, y)

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        """Class probabilities [n_rows, 3], columns in CLASS_LABELS order.

        If a training window happened to contain only a subset of the three
        classes, CatBoost returns fewer columns - they are placed back into
        the full CLASS_LABELS grid (absent classes get probability 0).
        """
        X = features.drop(columns=['timestamp'], errors='ignore')
        proba = np.asarray(self.model.predict_proba(X))
        present = [int(c) for c in self.model.classes_]
        if proba.shape[1] == len(CLASS_LABELS):
            return proba
        full = np.zeros((proba.shape[0], len(CLASS_LABELS)))
        for col, cls in enumerate(present):
            full[:, cls] = proba[:, col]
        return full

    def save(self) -> bytes:
        """Serialize the fitted model to native CatBoost 'cbm' bytes."""
        fd, path = tempfile.mkstemp(suffix='.cbm')
        try:
            os.close(fd)
            self.model.save_model(path, format='cbm')
            with open(path, 'rb') as f:
                return f.read()
        finally:
            os.remove(path)

    @classmethod
    def load(cls, model_bytes: bytes, configuration: GbdtModelKindModel | None = None) -> 'GbdtStockModel':
        """Deserialize from 'cbm' bytes back into a ready-to-predict model.

        The 'cbm' payload carries the trained hyperparameters, so the
        pre-train configuration is optional at inference time.
        """
        wrapper = cls.__new__(cls)
        wrapper.configuration = configuration
        wrapper.model = CatBoostClassifier(verbose=False, allow_writing_files=False)
        fd, path = tempfile.mkstemp(suffix='.cbm')
        try:
            with os.fdopen(fd, 'wb') as f:
                f.write(model_bytes)
            wrapper.model.load_model(path, format='cbm')
        finally:
            os.remove(path)
        return wrapper
