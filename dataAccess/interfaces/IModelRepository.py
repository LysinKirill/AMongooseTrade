import torch
from abc import ABC, abstractmethod
from typing import Any
from dataAccess.models.model.GetAllModelsInfo import GetAllModelsInfo
from dataAccess.models.model.GetModelResponse import GetModelResponse
from dataAccess.models.model.ModelType import ModelType
from dataAccess.models.model.ShortModelInfo import ShortModelInfo


class IModelRepository(ABC):
    @abstractmethod
    async def add_model(
            self,
            instrument_id: str,
            name: str,
            model_type: ModelType,
            model: torch.nn.Module,
            configuration: Any | None
        ) -> int:
        pass

    @abstractmethod
    async def get_model(
            self,
            model_id: int,
            model_for_init: torch.nn.Module | None = None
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
