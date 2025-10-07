import asyncio
from collections.abc import AsyncGenerator
from datetime import datetime

from app.domain.models.invest import TimeFrameModel
from app.domain.models.invest.CandleModel import CandleModel
from ml.TInvestDataProvider import TInvestDataProvider
from ml.data.interface.ICandleGenerator import ICandleGenerator


class HistoryCandleGenerator(ICandleGenerator):
    def __init__(
            self,
            invest_api_key: str,
            start_timestamp: datetime,
            end_timestamp: datetime,
            instrument_id: str
    ):
        self.candle_data = None
        self.invest_api_key = invest_api_key
        self.start_timestamp = start_timestamp
        self.end_timestamp = end_timestamp
        self.instrument_id = instrument_id

    async def load_data(
            self,
            candle_interval: TimeFrameModel,
            api_key: str | None = None
    ) -> None:
        provider = TInvestDataProvider(api_key=api_key if api_key is not None else self.invest_api_key)
        df = await provider.load_candle_data_for_period(
            period_start_utc=self.start_timestamp,
            period_end_utc=self.end_timestamp,
            instrument_id=self.instrument_id,
            candle_interval=candle_interval,
        )
        await provider.close()
        self.candle_data = [CandleModel(
            open=x.open,
            close=x.close,
            high=x.high,
            low=x.low,
            volume=x.volume,
            timestamp=x.time
        ) for x in df[['open', 'close', 'high', 'low', 'volume', 'time']].itertuples()]

    async def generate_candles(
            self,
            instrument_id: str,
            candle_interval: TimeFrameModel,
            preload_candles_count: int = 0,
            stop_event: asyncio.Event | None = None,
            api_key: str | None = None,
    ) -> AsyncGenerator[CandleModel | None, None]:
        await self.load_data(candle_interval)
        for candle in self.candle_data:
            yield candle
