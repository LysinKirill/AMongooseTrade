from dataclasses import dataclass
from datetime import datetime

from dataAccess.models.backtest.BacktestStatus import BacktestStatus


@dataclass(frozen=True)
class AddBacktestRequest:
    user_id: int
    model_id: int
    status: BacktestStatus
    profit: float
    trades_count: int
    initial_balance: float
    created_at: datetime
    buy_threshold: float
    sell_threshold: float
    started_at: datetime | None
    finished_at: datetime | None
    test_period_start: datetime | None
    test_period_end: datetime | None
    final_balance: float | None
    grid_search_id: int | None
