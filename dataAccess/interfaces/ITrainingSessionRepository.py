from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any
from app.domain.models.ml_model.CandleIntervalModel import CandleIntervalModel
from dataAccess.models.model.ModelType import ModelType
from dataAccess.models.model.TrainingSessionRecord import TrainingSessionRecord
from dataAccess.models.model.TrainingSessionStatus import TrainingSessionStatus

type TrainingSessionId = int


class ITrainingSessionRepository(ABC):
    @abstractmethod
    async def create_training_session(
            self,
            instrument_id: str,
            model_name: str,
            model_type: ModelType,
            configuration: Any | None,
            train_period_start: datetime,
            train_period_end: datetime,
            candle_interval: CandleIntervalModel,
            started_by_user_id: int,
            batch_size: int,
            learning_rate: float,
            epochs: int,
    ) -> TrainingSessionId:
        pass

    @abstractmethod
    async def get_training_session(
            self,
            training_session_id: TrainingSessionId
    ) -> TrainingSessionRecord | None:
        pass

    @abstractmethod
    async def get_training_sessions_by_status(
            self,
            status: TrainingSessionStatus
    ) -> list[TrainingSessionRecord]:
        pass

    @abstractmethod
    async def update_training_session_status(
            self,
            training_session_id: TrainingSessionId,
            status: TrainingSessionStatus,
            started_at: datetime | None = None,
            finished_at: datetime | None = None,
            created_model_id: int | None = None
    ) -> bool:
        pass
