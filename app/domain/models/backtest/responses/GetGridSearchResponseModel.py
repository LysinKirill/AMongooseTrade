from dataclasses import dataclass
from datetime import datetime

from app.domain.models.backtest.GridSearchResultModel import GridSearchResultModel
from app.domain.models.backtest.GridSearchStatusModel import GridSearchStatusModel
from app.domain.models.backtest import GridSearchId

@dataclass(frozen=True)
class GetGridSearchResponseModel:
    grid_search_id: GridSearchId
    model_id: int
    status: GridSearchStatusModel
    created_at: datetime
    period_from: datetime
    period_to: datetime
    result: GridSearchResultModel | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
