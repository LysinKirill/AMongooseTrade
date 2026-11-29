from dataclasses import dataclass
from typing import Any, Optional

from dataAccess.models.model.config.post_train.BasePostTrainConfigRecord import BasePostTrainConfigRecord


@dataclass(frozen=True)
class GbdtPostTrainConfigRecord(BasePostTrainConfigRecord):
    """Everything needed to reconstruct and trust a persisted GBDT model:
    the exact feature set it was trained on and the isotonic calibration
    fitted on the walk-forward val segment (feature engineering doc 06)."""
    feature_list_version: int
    feature_names: list[str]
    class_labels: list[str]
    # isotonic calibration over the 'upper' probability; None = uncalibrated
    calibration_x: Optional[list[float]] = None
    calibration_y: Optional[list[float]] = None
    # per-window walk-forward test metrics (doc 05): the model's own report
    window_metrics: Optional[list[dict[str, Any]]] = None

    @classmethod
    def from_query_row(cls, config_dict: dict[str, Any]):
        return cls(**config_dict)
