from dataclasses import dataclass
from datetime import datetime
from app.domain.models.invest.TimeFrameModel import TimeFrameModel


@dataclass(frozen=True)
class GetCandlesRequestModel:
    instrument_id: str
    timeframe: TimeFrameModel
    from_: datetime | None = None
    to: datetime | None = None
    api_key: str | None = None
