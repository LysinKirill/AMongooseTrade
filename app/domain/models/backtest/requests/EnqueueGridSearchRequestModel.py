from dataclasses import dataclass
from datetime import datetime
from app.domain.models.common.FloatIntervalModel import FloatIntervalModel


@dataclass(frozen=True)
class EnqueueGridSearchRequestModel:
    model_id: int
    from_: datetime
    to: datetime
    buy_thresholds: FloatIntervalModel
    sell_thresholds: FloatIntervalModel
    initial_balance: float
