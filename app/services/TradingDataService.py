from datetime import datetime, timedelta
from app.domain.exceptions.invest.AllowedTimeIntervalExceeded import AllowedTimeIntervalExceeded
from app.domain.models.invest.CandleModel import CandleModel
from app.domain.models.invest.MissingIntervalModel import MissingIntervalModel
from app.domain.models.invest.TimeFrameModel import TimeFrameModel
from app.domain.models.invest.requests.GetCandlesRequestModel import GetCandlesRequestModel
from app.domain.models.invest.requests.GetMissingPersistedCandlesRequestModel import GetMissingPersistedCandlesRequestModel
from app.domain.models.invest.requests.PersistCandlesRequestModel import PersistCandlesRequestModel
from app.domain.models.invest.responses.GetCandlesResponseModel import GetCandlesResponseModel
from app.domain.models.invest.responses.GetMissingPersistedCandlesResponseModel import GetMissingPersistedCandlesResponseModel
from app.domain.models.invest.responses.PersistCandlesResponseModel import PersistCandlesResponseModel
from app.domain.services.ITradingDataService import ITradingDataService
from dataAccess.interfaces.ICandleRepository import ICandleRepository
from dataAccess.models.candles.Candle import Candle
from dataAccess.models.candles.MissingInterval import MissingInterval
from dataAccess.models.candles.TimeFrame import TimeFrame
from externalClients.TInvestApi.handlers.MarketDataClient import MarketDataClient


class TradingDataService(ITradingDataService):
    def __init__(
            self,
            marketdata_client: MarketDataClient,
            candle_repository: ICandleRepository
    ):
        self.marketdata_client = marketdata_client
        self.candle_repository = candle_repository

    MAX_ALLOWED_INTERVAL_FOR_ONE_MINUTE_CANDLE_IN_HOURS = 40
    async def get_candles(self, request: GetCandlesRequestModel) -> GetCandlesResponseModel:
        max_allowed_seconds = TradingDataService.MAX_ALLOWED_INTERVAL_FOR_ONE_MINUTE_CANDLE_IN_HOURS * 3600
        request_interval_seconds = int((request.to - request.from_).total_seconds())

        if  request_interval_seconds > max_allowed_seconds:
            raise AllowedTimeIntervalExceeded(max_allowed_seconds, request_interval_seconds)

        client_response = await self.marketdata_client.get_candles(request)
        return GetCandlesResponseModel(
            candles=client_response
        )

    async def get_missing_persisted_candles(
            self,
            request: GetMissingPersistedCandlesRequestModel
    ) -> GetMissingPersistedCandlesResponseModel:
        db_missing_candles_response = await self.candle_repository.find_missing_candles(
            instrument_id=request.instrument_id,
            timeframe=TradingDataService._get_db_timeframe(request.timeframe),
            from_=request.from_,
            to=request.to
        )

        return GetMissingPersistedCandlesResponseModel(
            missing_intervals=list(map(TradingDataService._get_domain_missing_interval, db_missing_candles_response))
        )

    async def persist_candles(self, request: PersistCandlesRequestModel) -> PersistCandlesResponseModel:
        def is_overlapping(
                first_interval: tuple[datetime, datetime],
                second_interval: tuple[datetime, datetime]
        ) -> bool:
            return not (first_interval[0] >= second_interval[1] or first_interval[1] <= second_interval[0])

        max_interval_length = timedelta(hours=24)

        chunks = TradingDataService.split_time_interval(
            start=request.from_,
            end=request.to,
            max_length=max_interval_length
        )

        missing_intervals = await self.candle_repository.find_missing_candles(
            instrument_id=request.instrument_id,
            timeframe=TradingDataService._get_db_timeframe(request.timeframe),
            from_=request.from_,
            to=request.to
        )

        intervals_to_fetch = []
        for interval in chunks:
            for missing_interval in missing_intervals:
                if is_overlapping(interval, (missing_interval.start, missing_interval.end)):
                    intervals_to_fetch.append(interval)
                    break

        for interval in intervals_to_fetch:
            candles = await self.marketdata_client.get_candles(
                GetCandlesRequestModel(
                    instrument_id=request.instrument_id,
                    from_=interval[0],
                    to=interval[1],
                    timeframe=request.timeframe
                )
            )
            await self.candle_repository.persist_candles(
                instrument_id=request.instrument_id,
                timeframe=TradingDataService._get_db_timeframe(request.timeframe),
                candles=list(map(TradingDataService._get_db_candle, candles))
            )
        return PersistCandlesResponseModel(external_calls_count=len(intervals_to_fetch))

    @staticmethod
    def split_time_interval(
            start: datetime,
            end: datetime,
            max_length: timedelta
    ) -> list[tuple[datetime, datetime]]:
        intervals = []
        current_start = start
        while current_start < end:
            current_end = min(current_start + max_length, end)
            intervals.append((current_start, current_end))
            current_start = current_end
        return intervals

    @staticmethod
    def _get_db_timeframe(timeframe: TimeFrameModel) -> TimeFrame:
        match timeframe:
            case TimeFrameModel.OneMinute: return TimeFrame.ONE_MINUTE
            case TimeFrameModel.FiveMinutes: return TimeFrame.FIVE_MINUTES
            case TimeFrameModel.ThirtyMinutes: return TimeFrame.THIRTY_MINUTES
            case TimeFrameModel.OneHour: return TimeFrame.ONE_HOUR
            case TimeFrameModel.OneDay: return TimeFrame.ONE_DAY
        raise ValueError(f"Unknown domain timeframe: {timeframe}")

    @staticmethod
    def _get_db_candle(domain_candle: CandleModel) -> Candle:
        return Candle(
            open=domain_candle.open,
            high=domain_candle.high,
            low=domain_candle.low,
            close=domain_candle.close,
            volume=domain_candle.volume,
            timestamp=domain_candle.timestamp
        )

    @staticmethod
    def _get_domain_missing_interval(missing_interval_db: MissingInterval) -> MissingIntervalModel:
        return MissingIntervalModel(
            start=missing_interval_db.start,
            end=missing_interval_db.end
        )
