from abc import ABC, abstractmethod
from datetime import datetime

from dataAccess.models.backtest.GridSearchRecord import GridSearchRecord
from dataAccess.models.backtest.GridSerachStatus import GridSearchStatus


class IGridSearchRepository(ABC):
    @abstractmethod
    async def create_grid_search(
        self,
        search_period_start: datetime,
        search_period_end: datetime,
        model_id: int,
        started_by_user_id: int,
        min_buy_threshold: float,
        max_buy_threshold: float,
        buy_sample_count: int,
        min_sell_threshold: float,
        max_sell_threshold: float,
        sell_sample_count: int,
        initial_balance: float,
    ) -> int:
        pass

    @abstractmethod
    async def get_grid_search(self, grid_search_id: int) -> GridSearchRecord | None:
        pass

    @abstractmethod
    async def get_first_grid_search_by_status(self, status: GridSearchStatus) -> GridSearchRecord | None:
        pass

    @abstractmethod
    async def update_grid_search(
        self,
        backtest_id: int,
        status: GridSearchStatus,
        best_backtest_id: int | None = None,
        started_at: datetime | None = None,
        finished_at:datetime | None = None
    ) -> bool:
        pass

