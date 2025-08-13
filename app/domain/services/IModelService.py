from abc import ABC, abstractmethod

from app.domain.models.ml_model.TrainingSessionModel import TrainingSessionModel
from app.domain.models.ml_model.TrainingSessionStatusModel import TrainingSessionStatusModel
from app.domain.models.ml_model.requests.StartTrainingRequestModel import StartTrainingRequestModel
from app.domain.models.ml_model.responses.GetAllModelsInfoResponseModel import GetAllModelsInfoResponseModel
from app.domain.models.ml_model.responses.GetTrainingSessionsByStatusResponseModel import \
    GetTrainingSessionsByStatusResponseModel

type TrainingSessionId = int

class IModelService(ABC):
    @abstractmethod
    async def get_all_models_info(self) -> GetAllModelsInfoResponseModel:
        pass

    @abstractmethod
    async def start_model_training(self, request: StartTrainingRequestModel) -> TrainingSessionId:
        pass

    @abstractmethod
    async def get_training_session(self, training_session_id: TrainingSessionId) -> TrainingSessionModel:
        pass

    @abstractmethod
    async def get_training_sessions_by_status(self, status: TrainingSessionStatusModel) -> GetTrainingSessionsByStatusResponseModel:
        pass
