from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator
from app.domain.models.invest.CandleModel import CandleModel
from app.domain.models.invest.TimeFrameModel import TimeFrameModel


class ICandleGenerator(ABC):
    @abstractmethod
    async def generate_candles(
            self,
            instrument_id: str,
            candle_interval: TimeFrameModel,
            preload_candles_count: int = 0,
            api_key: str | None = None,
    ) -> AsyncGenerator[CandleModel | None, None]:
        pass
