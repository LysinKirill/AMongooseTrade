from dataclasses import dataclass

from app.domain.models.ml_model.configuration.pre_train.BaseModelKind import BaseModelKind


@dataclass(frozen=True)
class GbdtModelKindModel(BaseModelKind):
    """CatBoost hyperparameters (doc 03): small depths and slow learning are
    the regularized defaults for low-signal/noisy financial tabular data."""
    depth: int
    learning_rate: float
    iterations: int
    l2_leaf_reg: float = 3.0
