from abc import ABC, abstractmethod
from asyncio import Future
from datetime import datetime

from app.domain.models.ml_model.responses.GetGridSearchResponseModel import GridSearchId, GetGridSearchResponseModel
from app.domain.models.ml_model.TrainingResultModel import TrainingResultModel
from app.domain.models.ml_model.TrainingSessionModel import TrainingSessionModel, TrainingSessionId
from app.domain.models.ml_model.TrainingSessionStatusModel import TrainingSessionStatusModel
from app.domain.models.ml_model.requests.StartGridSearchRequestModel import StartGridSearchRequestModel
from app.domain.models.ml_model.requests.StartTrainingRequestModel import StartTrainingRequestModel
from app.domain.models.ml_model.responses.GetAllModelsInfoResponseModel import GetAllModelsInfoResponseModel
from app.domain.models.ml_model.responses.GetTrainingSessionsByStatusResponseModel import \
    GetTrainingSessionsByStatusResponseModel
type TrainingTask = Future[TrainingResultModel]

class IModelService(ABC):
    @abstractmethod
    async def get_all_models_info(self) -> GetAllModelsInfoResponseModel:
        pass

    @abstractmethod
    async def start_training_session(self, request: StartTrainingRequestModel) -> TrainingSessionId:
        pass

    @abstractmethod
    async def update_training_session(
            self,
            training_session_id: TrainingSessionId,
            new_status: TrainingSessionStatusModel,
            started_at: datetime | None = None,
            finished_at: datetime | None = None,
            created_model_id: int | None = None
    ) -> None:
        pass

    @abstractmethod
    async def train_model(self, training_session_id: TrainingSessionId) -> TrainingTask:
        pass

    @abstractmethod
    async def get_training_session(self, training_session_id: TrainingSessionId) -> TrainingSessionModel:
        pass

    @abstractmethod
    async def get_training_sessions_by_status(self, status: TrainingSessionStatusModel) -> GetTrainingSessionsByStatusResponseModel:
        pass

    @abstractmethod
    async def start_grid_search(self, request: StartGridSearchRequestModel) -> GridSearchId:
        pass

    @abstractmethod
    async def get_grid_search(self, grid_search_id: GridSearchId) -> GetGridSearchResponseModel:
        pass
