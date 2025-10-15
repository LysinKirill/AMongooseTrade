from abc import ABC, abstractmethod
from app.domain.models.backtest.BacktestModel import BacktestModel
from app.domain.models.backtest.BacktestStatusModel import BacktestStatusModel
from app.domain.models.backtest.GridSearchStatusModel import GridSearchStatusModel
from app.domain.models.backtest.requests.EnqueueBacktestRequestModel import EnqueueBacktestRequestModel
from app.domain.models.backtest.responses.EnqueueBacktestResponseModel import EnqueueBacktestResponseModel
from app.domain.models.backtest.responses.EnqueueGridSearchResponseModel import EnqueueGridSearchResponseModel
from app.domain.models.backtest.responses.GetBacktestForUserResponseModel import GetBacktestForUserResponseModel
from app.domain.models.backtest.requests.EnqueueGridSearchRequestModel import EnqueueGridSearchRequestModel
from app.domain.models.backtest import GridSearchId
from app.domain.models.backtest.GridSearchModel import GridSearchModel


class IBacktestService(ABC):
    @abstractmethod
    async def enqueue_backtest(self, request: EnqueueBacktestRequestModel) -> EnqueueBacktestResponseModel:
        pass

    @abstractmethod
    async def get_backtest(self, backtest_id: int) -> BacktestModel:
        pass

    @abstractmethod
    async def get_backtest_status(self, backtest_id: int) -> BacktestStatusModel:
        pass

    @abstractmethod
    async def get_first_backtest_by_status(self, status: BacktestStatusModel) -> BacktestModel | None:
        pass

    @abstractmethod
    async def run_backtest(self, backtest_id: int) -> None:
        pass

    @abstractmethod
    async def cancel_backtest(self, backtest_id: int) -> None:
        pass

    @abstractmethod
    async def update_backtest_status(self, backtest_id: int, status: BacktestStatusModel) -> None:
        pass

    @abstractmethod
    async def get_backtests_for_user(self) -> GetBacktestForUserResponseModel:
        pass

    @abstractmethod
    async def enqueue_grid_search(self, request: EnqueueGridSearchRequestModel) -> EnqueueGridSearchResponseModel:
        pass

    @abstractmethod
    async def get_grid_search(self, grid_search_id: GridSearchId) -> GridSearchModel:
        pass

    @abstractmethod
    async def get_first_grid_search_by_status(self, status: GridSearchStatusModel) -> GridSearchModel | None:
        pass

    @abstractmethod
    async def run_grid_search(self, grid_search_id: GridSearchId) -> None:
        pass

    @abstractmethod
    async def update_grid_search_status(self, grid_search_id: GridSearchId, status: GridSearchStatusModel) -> None:
        pass
