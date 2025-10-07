from dataclasses import dataclass
from datetime import datetime
from app.domain.models.ml_model.configuration.pre_train import ModelKindModel


@dataclass(frozen=True)
class StartTrainingRequestModel:
    instrument_id: str
    train_period_start: datetime
    train_period_end: datetime
    model_name: str
    model_kind: ModelKindModel
    learning_rate: float
    batch_size: int
    epochs: int
