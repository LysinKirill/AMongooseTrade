from dataclasses import dataclass
from datetime import datetime
from typing import Any

from dataAccess.models.model.CandleInterval import CandleInterval
from dataAccess.models.model.TrainingSessionStatus import TrainingSessionStatus


@dataclass(frozen=True)
class TrainingSessionRecord:
    id: int
    instrument_id: str
    status: TrainingSessionStatus
    started_at: datetime | None
    finished_at: datetime | None
    train_period_start: datetime
    train_period_end: datetime
    model_name: str
    model_type: str
    config: Any | None
    created_model_id: int | None
    candle_interval: CandleInterval
