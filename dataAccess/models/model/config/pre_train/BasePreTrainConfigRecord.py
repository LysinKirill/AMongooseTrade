from dataclasses import dataclass

from dataAccess.models.model.CandleInterval import CandleInterval


@dataclass(frozen=True)
class BasePreTrainConfigRecord:
    candle_interval: CandleInterval