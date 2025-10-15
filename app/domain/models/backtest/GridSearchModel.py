from dataclasses import dataclass
from datetime import datetime

from app.domain.models.backtest.GridSearchResultModel import GridSearchResultModel
from app.domain.models.backtest.GridSearchStatusModel import GridSearchStatusModel
from app.domain.models.backtest import GridSearchId
from app.domain.models.common.FloatIntervalModel import FloatIntervalModel


@dataclass(frozen=True)
class GridSearchModel:
    grid_search_id: GridSearchId
    model_id: int
    status: GridSearchStatusModel
    created_at: datetime
    period_from: datetime
    period_to: datetime
    started_by_user_id: int
    buy_thresholds: FloatIntervalModel
    sell_thresholds: FloatIntervalModel
    initial_balance: float
    result: GridSearchResultModel | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
