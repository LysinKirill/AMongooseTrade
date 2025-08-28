from dataclasses import dataclass

from app.domain.models.ml_model.TrainingSessionModel import TrainingSessionModel


@dataclass(frozen=True)
class GetTrainingSessionsByStatusResponseModel:
    sessions: list[TrainingSessionModel]
