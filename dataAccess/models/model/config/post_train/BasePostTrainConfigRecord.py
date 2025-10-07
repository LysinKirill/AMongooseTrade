from dataclasses import dataclass

from dataAccess.models.model.CandleInterval import CandleInterval


@dataclass(frozen=True)
class BasePostTrainConfigRecord:
    candle_interval: CandleInterval