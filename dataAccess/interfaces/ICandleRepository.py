from abc import ABC, abstractmethod
from datetime import datetime
from dataAccess.models.candles.Candle import Candle
from dataAccess.models.candles.MissingInterval import MissingInterval
from dataAccess.models.candles.TimeFrame import TimeFrame


class ICandleRepository(ABC):
    @abstractmethod
    async def get_candles(
            self,
            instrument_id: str,
            timeframe: TimeFrame,
            from_: datetime,
            to: datetime
    ) -> list[Candle]:
        pass

    @abstractmethod
    async def find_missing_candles(
            self,
            instrument_id: str,
            timeframe: TimeFrame,
            from_: datetime,
            to: datetime
    ) -> list[MissingInterval]:
        pass

    @abstractmethod
    async def persist_candles(
            self,
            instrument_id: str,
            timeframe: TimeFrame,
            candles: list[Candle]
    ):
        pass
