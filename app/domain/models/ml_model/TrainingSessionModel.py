from dataclasses import dataclass
from datetime import datetime
from app.domain.models.ml_model.CandleIntervalModel import CandleIntervalModel
from app.domain.models.ml_model.TrainingSessionStatusModel import TrainingSessionStatusModel
from app.domain.models.ml_model.model_kind import ModelKindModel
type TrainingSessionId = int


@dataclass(frozen=True)
class TrainingSessionModel:
    id: TrainingSessionId
    instrument_id: str
    status: TrainingSessionStatusModel
    started_at: datetime | None
    finished_at: datetime | None
    train_period_start: datetime
    train_period_end: datetime
    model_name: str
    model_kind: ModelKindModel
    trained_model_id: int | None
    candle_interval: CandleIntervalModel
    started_by_user_id: int
    batch_size: int
    learning_rate: float
    epochs: int
