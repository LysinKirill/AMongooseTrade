from abc import ABC, abstractmethod
from app.domain.models.invest.requests.GetCandlesRequestModel import GetCandlesRequestModel
from app.domain.models.invest.requests.GetMissingPersistedCandlesRequestModel import GetMissingPersistedCandlesRequestModel
from app.domain.models.invest.requests.PersistCandlesRequestModel import PersistCandlesRequestModel
from app.domain.models.invest.responses.GetCandlesResponseModel import GetCandlesResponseModel
from app.domain.models.invest.responses.GetMissingPersistedCandlesResponseModel import GetMissingPersistedCandlesResponseModel
from app.domain.models.invest.responses.PersistCandlesResponseModel import PersistCandlesResponseModel


class ITradingDataService(ABC):
    @abstractmethod
    async def get_candles(self, request: GetCandlesRequestModel) -> GetCandlesResponseModel:
        pass

    @abstractmethod
    async def get_missing_persisted_candles(
            self,
            request: GetMissingPersistedCandlesRequestModel
    ) -> GetMissingPersistedCandlesResponseModel:
        pass

    @abstractmethod
    async def persist_candles(self, request: PersistCandlesRequestModel) -> PersistCandlesResponseModel:
        pass
