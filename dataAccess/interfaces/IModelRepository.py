import torch
from abc import ABC, abstractmethod

from app.domain.models.ml_model.configuration.pre_train import ModelKindModel
from dataAccess.models.model.GetAllModelsInfo import GetAllModelsInfo
from dataAccess.models.model.GetModelResponse import GetModelResponse
from dataAccess.models.model.ModelType import ModelType
from dataAccess.models.model.ShortModelInfo import ShortModelInfo
from ml.module.GbdtStockModel import GbdtStockModel


class IModelRepository(ABC):
    @abstractmethod
    async def add_model(
            self,
            instrument_id: str,
            name: str,
            model_type: ModelType,
            model: torch.nn.Module | GbdtStockModel,
            configuration: ModelKindModel
        ) -> int:
        pass

    @abstractmethod
    async def get_model(
            self,
            model_id: int
    ) -> GetModelResponse | None:
        pass

    @abstractmethod
    async def get_short_model_info(
            self,
            model_id: int
    ) -> ShortModelInfo | None:
        pass

    @abstractmethod
    async def get_all_models_info(self) -> GetAllModelsInfo:
        pass
