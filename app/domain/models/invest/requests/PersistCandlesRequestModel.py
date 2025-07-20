from dataclasses import dataclass
from datetime import datetime
from app.domain.models.invest.TimeFrameModel import TimeFrameModel


@dataclass(frozen=True)
class PersistCandlesRequestModel:
    instrument_id: str
    timeframe: TimeFrameModel
    from_: datetime
    to: datetime
