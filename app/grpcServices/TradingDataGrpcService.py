from app.debug.ExceptionHandler import exception_handler
from app.domain.models.invest.MissingIntervalModel import MissingIntervalModel
from app.domain.models.invest.TimeFrameModel import TimeFrameModel
from app.domain.models.invest.requests.GetCandlesRequestModel import GetCandlesRequestModel
from app.domain.models.invest.requests.GetMissingPersistedCandlesRequestModel import \
    GetMissingPersistedCandlesRequestModel
from app.domain.models.invest.requests.PersistCandlesRequestModel import PersistCandlesRequestModel
from app.domain.services.IClaimValuesService import IClaimValuesService
from app.domain.services.ITradingDataService import ITradingDataService
from app.infrastructure.JwtAuthorizationDecorator import jwt_authorization
from app.infrastructure.RequestResponseLogging import request_response_logging
from app.proto import trading_data_pb2, trading_data_pb2_grpc


class TradingDataGrpcService(trading_data_pb2_grpc.TradingDataServiceServicer):
    def __init__(
            self,
            claim_values_service: IClaimValuesService,
            trading_data_service: ITradingDataService
    ):
        self.claim_values_service = claim_values_service
        self.trading_data_service = trading_data_service

    @exception_handler
    @request_response_logging()
    @jwt_authorization
    async def GetMissingPersistedCandles(self, request, context):
        request_model = GetMissingPersistedCandlesRequestModel(
            instrument_id=request.instrument_id,
            timeframe=TradingDataGrpcService._get_domain_timeframe(request.timeframe),
            from_=getattr(request, "from").ToDatetime() if request.HasField("from") else None,
            to=request.to.ToDatetime() if request.HasField("to") else None
        )
        response = await self.trading_data_service.get_missing_persisted_candles(request_model)
        return trading_data_pb2.GetMissingPersistedCandlesResponse(
            missing_intervals=list(map(TradingDataGrpcService._get_proto_missing_interval, response.missing_intervals))
        )

    @exception_handler
    @request_response_logging()
    @jwt_authorization
    async def LoadCandles(self, request, context):
        request_model = PersistCandlesRequestModel(
            instrument_id=request.instrument_id,
            timeframe=TradingDataGrpcService._get_domain_timeframe(request.timeframe),
            from_=getattr(request, "from").ToDatetime() if request.HasField("from") else None,
            to=request.to.ToDatetime() if request.HasField("to") else None
        )
        response = await self.trading_data_service.persist_candles(request_model)

        return trading_data_pb2.PersistCandlesResponse(
            external_calls_count=response.external_calls_count
        )

    @exception_handler
    @request_response_logging()
    @jwt_authorization
    async def GetCandles(self, request, context):
        request_model = GetCandlesRequestModel(
            instrument_id=request.instrument_id,
            from_=getattr(request, "from").ToDatetime() if request.HasField("from") else None,
            to=request.to.ToDatetime() if request.HasField("to") else None,
            timeframe=TradingDataGrpcService._get_domain_timeframe(request.timeframe)
        )
        response = await self.trading_data_service.get_candles(request_model)

        return trading_data_pb2.GetCandlesResponse(candles=
        [trading_data_pb2.Candle(
            timestamp=candle.timestamp,
            open=candle.open,
            high=candle.high,
            low=candle.low,
            close=candle.close
        ) for candle in response.candles])


    _proto_to_domain_timeframe_mapping = {
        trading_data_pb2.TimeFrame.TimeFrame_Unknown:         TimeFrameModel.Unknown,
        trading_data_pb2.TimeFrame.TimeFrame_OneMinute:       TimeFrameModel.OneMinute,
        trading_data_pb2.TimeFrame.TimeFrame_FiveMinutes:     TimeFrameModel.FiveMinutes,
        trading_data_pb2.TimeFrame.TimeFrame_ThirtyMinutes:   TimeFrameModel.ThirtyMinutes,
        trading_data_pb2.TimeFrame.TimeFrame_OneHour:         TimeFrameModel.OneHour,
    }

    @staticmethod
    def _get_domain_timeframe(proto_timeframe) -> TimeFrameModel:
        return TradingDataGrpcService \
            ._proto_to_domain_timeframe_mapping \
            .get(proto_timeframe, TimeFrameModel.Unknown)

    @staticmethod
    def _get_proto_missing_interval(domain_missing_interval: MissingIntervalModel) -> trading_data_pb2.MissingInterval:
        return trading_data_pb2.MissingInterval(
            start=domain_missing_interval.start,
            end=domain_missing_interval.end
        )
