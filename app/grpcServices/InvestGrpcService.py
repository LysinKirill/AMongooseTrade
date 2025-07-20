import grpc

from app.debug.ExceptionHandler import exception_handler
from app.domain.models.invest import InstrumentModel
from app.domain.models.invest.InstrumentStatType import InstrumentStatType
from app.domain.models.invest.MissingIntervalModel import MissingIntervalModel
from app.domain.models.invest.TimeFrameModel import TimeFrameModel
from app.domain.models.invest.requests.GetCandlesRequestModel import GetCandlesRequestModel
from app.domain.models.invest.requests.GetInstrumentStatRequestModel import GetInstrumentStatRequestModel
from app.domain.models.invest.requests.GetMissingPersistedCandlesRequestModel import GetMissingPersistedCandlesRequestModel
from app.domain.models.invest.requests.PersistCandlesRequestModel import PersistCandlesRequestModel
from app.domain.services.IClaimValuesService import IClaimValuesService
from app.domain.services.IInvestService import IInvestService
from app.infrastructure.JwtAuthorizationDecorator import jwt_authorization
from app.infrastructure.RequestResponseLogging import request_response_logging
from app.proto import invest_pb2, invest_pb2_grpc


class InvestGrpcService(invest_pb2_grpc.InvestServiceServicer):
    def __init__(
            self,
            invest_service: IInvestService,
            claim_values_service: IClaimValuesService
    ):
        self.invest_service = invest_service
        self.claim_values_service = claim_values_service

    @exception_handler
    @request_response_logging()
    @jwt_authorization
    async def GetSupportedInstruments(self, request, context):
        response = await self.invest_service.get_supported_instruments()
        return invest_pb2.GetSupportedInstrumentsResponse(instruments=
        [InvestGrpcService.__get_instrument_from_model(instrument) for instrument in response.instruments])

    @exception_handler
    @request_response_logging()
    @jwt_authorization
    async def GetCandles(self, request, context):
        request_model = GetCandlesRequestModel(
            instrument_id=request.instrument_id,
            from_=getattr(request, "from").ToDatetime() if request.HasField("from") else None,
            to=request.to.ToDatetime() if request.HasField("to") else None,
            timeframe=InvestGrpcService._get_domain_timeframe(request.timeframe)
        )
        response = await self.invest_service.get_candles(request_model)

        return invest_pb2.GetCandlesResponse(candles=
        [invest_pb2.Candle(
            timestamp=candle.timestamp,
            open=candle.open,
            high=candle.high,
            low=candle.low,
            close=candle.close
        ) for candle in response.candles])

    @exception_handler
    @request_response_logging()
    @jwt_authorization
    async def GetInstrumentStat(self, request, context):
        request_model = GetInstrumentStatRequestModel(
            instrument_id=request.instrument_id,
            stat_type=InvestGrpcService._get_domain_stat_type(request.stat_type),
            from_=getattr(request, "from").ToDatetime() if request.HasField("from") else None,
            to=request.to.ToDatetime() if request.HasField("to") else None,
        )
        response = await self.invest_service.get_instrument_stat(request_model)

        if response.stat_value is None:
            await context.abort(
                grpc.StatusCode.NOT_FOUND,
                f"Unable to get value of stat \"{request_model.stat_type.name}\" for instrument \"{request_model.instrument_id}\" for the given period"
            )
            return invest_pb2.GetInstrumentStatResponse()

        return invest_pb2.GetInstrumentStatResponse(stat_value=response.stat_value)

    @exception_handler
    @request_response_logging()
    @jwt_authorization
    async def GetMissingPersistedCandles(self, request, context):
        request_model = GetMissingPersistedCandlesRequestModel(
            instrument_id=request.instrument_id,
            timeframe=InvestGrpcService._get_domain_timeframe(request.timeframe),
            from_=getattr(request, "from").ToDatetime() if request.HasField("from") else None,
            to=request.to.ToDatetime() if request.HasField("to") else None
        )
        response = await self.invest_service.get_missing_persisted_candles(request_model)
        return invest_pb2.GetMissingPersistedCandlesResponse(
            missing_intervals=list(map(InvestGrpcService._get_proto_missing_interval, response.missing_intervals))
        )

    @exception_handler
    @request_response_logging()
    @jwt_authorization
    async def LoadCandles(self, request, context):
        request_model = PersistCandlesRequestModel(
            instrument_id=request.instrument_id,
            timeframe=InvestGrpcService._get_domain_timeframe(request.timeframe),
            from_=getattr(request, "from").ToDatetime() if request.HasField("from") else None,
            to=request.to.ToDatetime() if request.HasField("to") else None
        )
        response = await self.invest_service.persist_candles(request_model)

        return invest_pb2.PersistCandlesResponse(
            external_calls_count=response.external_calls_count
        )

    @staticmethod
    def __get_instrument_from_model(instrument: InstrumentModel.InstrumentModel):
        return invest_pb2.InstrumentInfo(
            id=instrument.id,
            figi={"value" : instrument.figi},
            name=instrument.name,
            lot=instrument.lot,
            currency=instrument.currency,
            sector=instrument.sector,
            buy_available=instrument.buy_available,
            sell_available=instrument.sell_available,
        )

    _proto_to_domain_stat_type_mapping = {
        invest_pb2.StatType.StatType_Unknown:                               InstrumentStatType.Unknown,
        invest_pb2.StatType.StatType_BollingerBandLower:                    InstrumentStatType.BollingerBandLower,
        invest_pb2.StatType.StatType_BollingerBandMiddle:                   InstrumentStatType.BollingerBandMiddle,
        invest_pb2.StatType.StatType_BollingerBandUpper:                    InstrumentStatType.BollingerBandUpper,
        invest_pb2.StatType.StatType_ExponentialMovingAverage:              InstrumentStatType.ExponentialMovingAverage,
        invest_pb2.StatType.StatType_RelativeStrengthIndex:                 InstrumentStatType.RelativeStrengthIndex,
        invest_pb2.StatType.StatType_MovingAverageConvergenceDivergence:    InstrumentStatType.MovingAverageConvergenceDivergence,
        invest_pb2.StatType.StatType_MovingAverage:                         InstrumentStatType.MovingAverage,
    }
    @staticmethod
    def _get_domain_stat_type(request_stat_type) -> InstrumentStatType:
        return InvestGrpcService\
            ._proto_to_domain_stat_type_mapping\
            .get(request_stat_type, InstrumentStatType.Unknown)

    _proto_to_domain_timeframe_mapping = {
        invest_pb2.TimeFrame.TimeFrame_Unknown:       TimeFrameModel.Unknown,
        invest_pb2.TimeFrame.TimeFrame_OneMinute:     TimeFrameModel.OneMinute,
        invest_pb2.TimeFrame.TimeFrame_FiveMinutes:   TimeFrameModel.FiveMinutes,
        invest_pb2.TimeFrame.TimeFrame_ThirtyMinutes: TimeFrameModel.ThirtyMinutes,
        invest_pb2.TimeFrame.TimeFrame_OneHour:      TimeFrameModel.OneHour,
    }
    @staticmethod
    def _get_domain_timeframe(proto_timeframe) -> TimeFrameModel:
        return InvestGrpcService\
            ._proto_to_domain_timeframe_mapping\
            .get(proto_timeframe, TimeFrameModel.Unknown)

    @staticmethod
    def _get_proto_missing_interval(domain_missing_interval: MissingIntervalModel) -> invest_pb2.MissingInterval:
        return invest_pb2.MissingInterval(
            start=domain_missing_interval.start,
            end=domain_missing_interval.end
        )