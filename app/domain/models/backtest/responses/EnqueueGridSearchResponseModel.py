from app.domain.models.backtest import GridSearchId
from dataclasses import dataclass


@dataclass(frozen=True)
class EnqueueGridSearchResponseModel:
    grid_search_id: GridSearchId
