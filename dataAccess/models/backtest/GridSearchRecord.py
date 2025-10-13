from dataclasses import dataclass
from datetime import datetime

from dataAccess.models.backtest.GridSearchResultRecord import GridSearchResultRecord
from dataAccess.models.backtest.GridSerachStatus import GridSearchStatus


@dataclass
class GridSearchRecord:
    id: int
    created_at: datetime
    search_period_start: datetime
    search_period_end: datetime
    status: GridSearchStatus
    model_id: int
    started_by_user_id: int
    min_buy_threshold: float
    max_buy_threshold: float
    buy_sample_count: int
    min_sell_threshold: float
    max_sell_threshold: float
    sell_sample_count: int
    initial_balance: float
    started_at: datetime | None = None
    finished_at: datetime | None = None
    result: GridSearchResultRecord | None = None

    @classmethod
    def from_query_row(
            cls,
            id: int,
            created_at: datetime,
            search_period_start: datetime,
            search_period_end: datetime,
            status: GridSearchStatus,
            model_id: int,
            started_by_user_id: int,
            min_buy_threshold: float,
            max_buy_threshold: float,
            buy_sample_count: int,
            min_sell_threshold: float,
            max_sell_threshold: float,
            sell_sample_count: int,
            initial_balance: float,
            started_at: datetime,
            finished_at: datetime,
            best_buy_threshold: float,
            best_sell_threshold: float,
            best_final_portfolio_value: float
    ):
        return cls(
            id=id,
            created_at=created_at,
            search_period_start=search_period_start,
            search_period_end=search_period_end,
            status=GridSearchStatus(status),
            model_id=model_id,
            started_by_user_id=started_by_user_id,
            min_buy_threshold=min_buy_threshold,
            max_buy_threshold=max_buy_threshold,
            buy_sample_count=buy_sample_count,
            min_sell_threshold=min_sell_threshold,
            max_sell_threshold=max_sell_threshold,
            sell_sample_count=sell_sample_count,
            initial_balance=initial_balance,
            started_at=started_at,
            finished_at=finished_at,
            result=GridSearchResultRecord(
                best_buy_threshold=best_buy_threshold,
                best_sell_threshold=best_sell_threshold,
                final_portfolio_value=best_final_portfolio_value
            ),
        )
