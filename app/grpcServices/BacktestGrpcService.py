import google
from google.protobuf import empty_pb2

from app.debug.ExceptionHandler import exception_handler
from app.domain.models.backtest.BacktestModel import BacktestModel
from app.domain.models.backtest.BacktestStatusModel import BacktestStatusModel
from app.domain.models.backtest.GridSearchResultModel import GridSearchResultModel
from app.domain.models.backtest.GridSearchStatusModel import GridSearchStatusModel
from app.domain.models.backtest.requests.EnqueueBacktestRequestModel import EnqueueBacktestRequestModel
from app.domain.models.backtest.requests.EnqueueGridSearchRequestModel import EnqueueGridSearchRequestModel
from app.domain.models.common.FloatIntervalModel import FloatIntervalModel
from app.domain.models.ml_model.ShortModelInfoModel import ShortModelInfoModel
from app.domain.models.ml_model.TrainingSessionStatusModel import TrainingSessionStatusModel
from app.domain.models.user.UserInfoModel import UserInfoModel
from app.domain.services.IBacktestService import IBacktestService
from app.domain.services.IClaimValuesService import IClaimValuesService
from app.infrastructure.JwtAuthorizationDecorator import jwt_authorization
from app.infrastructure.RequestResponseLogging import request_response_logging
from app.proto import backtest_pb2, backtest_pb2_grpc, model_pb2


class BacktestGrpcService(backtest_pb2_grpc.BacktestServiceServicer):
    def __init__(
        self,
        claim_values_service: IClaimValuesService,
        backtest_service: IBacktestService
    ):
        self.claim_values_service = claim_values_service
        self.backtest_service = backtest_service

    @exception_handler
    @request_response_logging()
    @jwt_authorization
    async def StartBacktest(self, request: backtest_pb2.StartBacktestRequest, context):
        user_email = await self.claim_values_service.get_email()
        enqueue_result = await self.backtest_service.enqueue_backtest(
            EnqueueBacktestRequestModel(
                user_email=user_email,
                model_id=request.model_id,
                from_=request.from_.ToDatetime(),
                to=request.to.ToDatetime(),
                initial_balance=request.initial_balance,
                buy_threshold=request.buy_threshold.value if request.HasField("buy_threshold") else None,
                sell_threshold=request.sell_threshold.value if request.HasField("sell_threshold") else None,
            )
        )

        return backtest_pb2.StartBacktestResponse(backtest_id=enqueue_result.backtest_id)

    @exception_handler
    @request_response_logging()
    @jwt_authorization
    async def GetBacktestStatus(self, request, context):
        backtest_status = await self.backtest_service.get_backtest_status(request.backtest_id)
        return backtest_pb2.GetBacktestStatusResponse(
            status=BacktestGrpcService._get_grpc_backtest_status(backtest_status)
        )

    @exception_handler
    @request_response_logging()
    @jwt_authorization
    async def GetBacktest(self, request, context):
        backtest = await self.backtest_service.get_backtest(request.backtest_id)
        return BacktestGrpcService._get_grpc_backtest(backtest)

    @exception_handler
    @request_response_logging()
    @jwt_authorization
    async def CancelBacktest(self, request, context):
        await self.backtest_service.cancel_backtest(request.backtest_id)
        return empty_pb2.Empty()

    @exception_handler
    @request_response_logging()
    @jwt_authorization
    async def GetAllUserBacktests(self, request, context):
        response = await self.backtest_service.get_backtests_for_user()
        return backtest_pb2.GetAllUserBacktestsResponse(
            backtests=list(map(BacktestGrpcService._get_grpc_backtest, response.backtests))
        )

    @exception_handler
    @request_response_logging()
    @jwt_authorization
    async def StartGridSearch(
            self,
            request: backtest_pb2.StartGridSearchRequest,
            context
    ) -> backtest_pb2.StartGridSearchResponse:
        start_grid_search_request = EnqueueGridSearchRequestModel(
            model_id=request.model_id,
            from_=request.from_.ToDatetime(),
            to=request.to.ToDatetime(),
            buy_thresholds=BacktestGrpcService._get_domain_float_interval(request.buy_thresholds),
            sell_thresholds=BacktestGrpcService._get_domain_float_interval(request.sell_thresholds),
            initial_balance=request.initial_balance,
        )
        start_result = await self.backtest_service.enqueue_grid_search(start_grid_search_request)
        return backtest_pb2.StartGridSearchResponse(grid_search_id=start_result.grid_search_id)

    @exception_handler
    @request_response_logging()
    @jwt_authorization
    async def GetGridSearch(
            self,
            request: backtest_pb2.GetGridSearchRequest,
            context
    ) -> backtest_pb2.GetGridSearchResponse:
        grid_search = await self.backtest_service.get_grid_search(request.grid_search_id)
        return backtest_pb2.GetGridSearchResponse(
            grid_search_id=grid_search.grid_search_id,
            model_id=grid_search.model_id,
            status=BacktestGrpcService._get_grpc_grid_search_status(grid_search.status),
            result=BacktestGrpcService._get_grpc_grid_search_result(grid_search.result),
            created_at=grid_search.created_at,
            started_at=grid_search.started_at,
            finished_at=grid_search.finished_at,
            period_from=grid_search.period_from,
            period_to=grid_search.period_to,
            buy_thresholds=BacktestGrpcService._get_grpc_float_range(grid_search.buy_thresholds),
            sell_thresholds=BacktestGrpcService._get_grpc_float_range(grid_search.sell_thresholds),
            initial_balance=grid_search.initial_balance,
        )

    @staticmethod
    def _get_grpc_grid_search_result(domain_grid_search_result: GridSearchResultModel) -> backtest_pb2.GridSearchResult:
        return backtest_pb2.GridSearchResult(
            best_buy_threshold=domain_grid_search_result.best_buy_threshold,
            best_sell_threshold=domain_grid_search_result.best_sell_threshold,
            profit=domain_grid_search_result.profit,
        )

    @staticmethod
    def _get_grpc_grid_search_status(domain_grid_search_status: GridSearchStatusModel) -> backtest_pb2.GridSearchStatus:
        match domain_grid_search_status:
            case GridSearchStatusModel.PENDING:     return backtest_pb2.GridSearchStatus.GridSearchStatus_Pending
            case GridSearchStatusModel.RUNNING:     return backtest_pb2.GridSearchStatus.GridSearchStatus_Running
            case GridSearchStatusModel.COMPLETED:   return backtest_pb2.GridSearchStatus.GridSearchStatus_Completed
            case GridSearchStatusModel.FAILED:      return backtest_pb2.GridSearchStatus.GridSearchStatus_Failed
            case GridSearchStatusModel.CANCELLED:   return backtest_pb2.GridSearchStatus.GridSearchStatus_Cancelled
        return backtest_pb2.GridSearchStatus.GridSearchStatus_Unknown

    @staticmethod
    def _get_domain_float_interval(grpc_range: backtest_pb2.Range) -> FloatIntervalModel:
        return FloatIntervalModel(
            start=grpc_range.start,
            stop=grpc_range.stop,
            number_of_points=grpc_range.number_of_points,
        )

    @staticmethod
    def _get_grpc_float_range(float_interval: FloatIntervalModel) -> backtest_pb2.Range:
        return backtest_pb2.Range(
            start=float_interval.start,
            stop=float_interval.stop,
            number_of_points=float_interval.number_of_points,
        )

    @staticmethod
    def _get_grpc_backtest_status(domain_backtest_status: BacktestStatusModel) -> backtest_pb2.BacktestStatus:
        match domain_backtest_status:
            case BacktestStatusModel.UNKNOWN:   return backtest_pb2.BacktestStatus.BacktestStatus_Unknown
            case BacktestStatusModel.PENDING:   return backtest_pb2.BacktestStatus.BacktestStatus_Pending
            case BacktestStatusModel.FAILED:    return backtest_pb2.BacktestStatus.BacktestStatus_Failed
            case BacktestStatusModel.RUNNING:   return backtest_pb2.BacktestStatus.BacktestStatus_Running
            case BacktestStatusModel.COMPLETED: return backtest_pb2.BacktestStatus.BacktestStatus_Completed
            case BacktestStatusModel.CANCELLED: return backtest_pb2.BacktestStatus.BacktestStatus_Cancelled
        return backtest_pb2.BacktestStatus.BacktestStatus_Unknown

    @staticmethod
    def _get_grpc_user(domain_user: UserInfoModel) -> backtest_pb2.UserInfo:
        return backtest_pb2.UserInfo(
            id=domain_user.id,
            email=domain_user.email,
        )

    @staticmethod
    def _get_grpc_backtest(domain_backtest: BacktestModel) -> backtest_pb2.BacktestInfo:
        return backtest_pb2.BacktestInfo(
            backtest_id=domain_backtest.id,
            user_info=BacktestGrpcService._get_grpc_user(domain_backtest.user_info),
            started_at=domain_backtest.started_at,
            finished_at=domain_backtest.finished_at,
            test_period_start=domain_backtest.test_period_start,
            test_period_end=domain_backtest.test_period_end,
            status=BacktestGrpcService._get_grpc_backtest_status(domain_backtest.status),
            profit=domain_backtest.profit,
            trades_count=domain_backtest.trades_count,
            initial_balance=domain_backtest.initial_balance,
            final_balance=domain_backtest.final_balance,
            created_at=domain_backtest.created_at,
            model_info=BacktestGrpcService._get_grpc_model_info(domain_backtest.model_info),
            sell_threshold=domain_backtest.sell_threshold,
            buy_threshold=domain_backtest.buy_threshold,
        )

    @staticmethod
    def _get_grpc_model_info(domain_model: ShortModelInfoModel) -> backtest_pb2.ShortModelInfo:
        return backtest_pb2.ShortModelInfo(
            id=domain_model.id,
            instrument_id=domain_model.instrument_id,
            name=domain_model.name,
            type=domain_model.model_type,
            created_at=domain_model.created_at,
        )

    @staticmethod
    def _get_domain_training_session_status(training_status: model_pb2.TrainingSessionStatus) -> TrainingSessionStatusModel:
        match training_status:
            case model_pb2.TrainingSessionStatus.TrainingSessionStatus_Pending:     return TrainingSessionStatusModel.PENDING
            case model_pb2.TrainingSessionStatus.TrainingSessionStatus_Running:     return TrainingSessionStatusModel.RUNNING
            case model_pb2.TrainingSessionStatus.TrainingSessionStatus_Failed:      return TrainingSessionStatusModel.FAILED
            case model_pb2.TrainingSessionStatus.TrainingSessionStatus_Completed:   return TrainingSessionStatusModel.COMPLETED
            case model_pb2.TrainingSessionStatus.TrainingSessionStatus_Cancelled:   return TrainingSessionStatusModel.CANCELLED
        raise ValueError(f"Training session status {training_status} is not supported")

