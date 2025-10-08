import numpy as np
import numpy.typing as npt
from google.protobuf import empty_pb2, wrappers_pb2
from app.debug.ExceptionHandler import exception_handler
from app.domain.exceptions.validation.ValidationErrorCode import ValidationErrorCode
from app.domain.exceptions.validation.ValidationException import ValidationException
from app.domain.models.execution.ExecutionModel import ExecutionModel
from app.domain.models.execution.ExecutionStatusModel import ExecutionStatusModel
from app.domain.models.execution.requests.CreateExecutionRequestModel import CreateExecutionRequestModel
from app.domain.models.ml_model.CandleIntervalModel import CandleIntervalModel
from app.domain.models.ml_model.GridSearchResultModel import GridSearchResultModel
from app.domain.models.ml_model.GridSearchStatusModel import GridSearchStatusModel
from app.domain.models.ml_model.ShortModelInfoModel import ShortModelInfoModel
from app.domain.models.ml_model.TrainingSessionModel import TrainingSessionModel
from app.domain.models.ml_model.TrainingSessionStatusModel import TrainingSessionStatusModel
from app.domain.models.ml_model.configuration.pre_train import ModelKindModel
from app.domain.models.ml_model.configuration.pre_train.LstmModelKindModel import LstmModelKindModel
from app.domain.models.ml_model.requests.StartGridSearchRequestModel import StartGridSearchRequestModel
from app.domain.models.ml_model.requests.StartTrainingRequestModel import StartTrainingRequestModel
from app.domain.models.user.UserInfoModel import UserInfoModel
from app.domain.services.IClaimValuesService import IClaimValuesService
from app.domain.services.IModelExecutionService import IModelExecutionService
from app.domain.services.IModelService import IModelService
from app.infrastructure.JwtAuthorizationDecorator import jwt_authorization
from app.infrastructure.RequestResponseLogging import request_response_logging
from app.proto import model_pb2, model_pb2_grpc


class ModelGrpcService(model_pb2_grpc.ModelServiceServicer):
    def __init__(
            self,
            model_service: IModelService,
            model_execution_service: IModelExecutionService,
            claim_values_service: IClaimValuesService
    ):
        self.model_service = model_service
        self.model_execution_service = model_execution_service
        self.claim_values_service = claim_values_service

    @exception_handler
    @request_response_logging()
    @jwt_authorization
    async def GetAllModels(self, request, context):
        response = await self.model_service.get_all_models_info()
        return model_pb2.GetAllModelsResponse(
            models=list(map(ModelGrpcService._get_ml_model_info_from_model, response.models))
        )

    @exception_handler
    @request_response_logging()
    @jwt_authorization
    async def StartExecution(self, request, context):
        if request.max_execution_duration_seconds <= 0:
            raise ValidationException(ValidationErrorCode.ExpectedPositiveValue, "max execution duration must be positive")
        if request.initial_balance <= 0:
            raise ValidationException(ValidationErrorCode.ExpectedPositiveValue, "allocated balance must be positive")

        user_email = await self.claim_values_service.get_email()
        started_execution_id = await self.model_execution_service.create_execution(
            CreateExecutionRequestModel(
                user_email=user_email,
                model_id=request.model_id,
                allocated_balance=request.initial_balance,
                max_duration_in_seconds=request.max_execution_duration_seconds
            )
        )
        return model_pb2.StartExecutionResponse(execution_id=started_execution_id)

    @exception_handler
    @request_response_logging()
    @jwt_authorization
    async def GetExecutionStatus(self, request, context):
        response = await self.model_execution_service.get_execution_status(request.execution_id)
        return model_pb2.GetExecutionStatusResponse(status=ModelGrpcService._get_grpc_execution_status(response))

    @exception_handler
    @request_response_logging()
    @jwt_authorization
    async def GetExecutionInfo(self, request, context):
        response = await self.model_execution_service.get_execution(request.execution_id)
        return ModelGrpcService._get_grpc_execution(response)

    @exception_handler
    @request_response_logging()
    @jwt_authorization
    async def StopExecution(self, request, context):
        await self.model_execution_service.stop_execution(request.execution_id)
        return empty_pb2.Empty()

    @exception_handler
    @request_response_logging()
    @jwt_authorization
    async def StartTraining(self, request: model_pb2.StartTrainingRequest, context) -> model_pb2.StartTrainingResponse:
        start_model_training_request = StartTrainingRequestModel(
            instrument_id=request.instrument_id,
            train_period_start=request.train_period_start.ToDatetime(),
            train_period_end=request.train_period_end.ToDatetime(),
            model_name=request.model_name,
            model_kind=ModelGrpcService._get_domain_model_kind(request.model_kind),
            learning_rate=request.learning_rate,
            epochs=request.epochs,
            batch_size=request.batch_size,
        )
        started_training_session_id = await self.model_service.start_training_session(start_model_training_request)
        return model_pb2.StartTrainingResponse(training_session_id=started_training_session_id)

    @exception_handler
    @request_response_logging()
    @jwt_authorization
    async def GetTrainingSession(self, request: model_pb2.GetTrainingSessionRequest, context) -> model_pb2.TrainingSession:
        training_session = await self.model_service.get_training_session(request.training_session_id)
        return ModelGrpcService._get_grpc_training_session(training_session)

    @exception_handler
    @request_response_logging()
    @jwt_authorization
    async def GetTrainingSessionsByStatus(
            self,
            request: model_pb2.GetTrainingSessionsByStatusRequest,
            context
    ) -> model_pb2.GetTrainingSessionsByStatusResponse:
        #TODO: either filter by user id or add admin role requirement for handler
        response = await self.model_service.get_training_sessions_by_status(ModelGrpcService._get_domain_training_session_status(request.status))
        return model_pb2.GetTrainingSessionsByStatusResponse(
            sessions=list(map(ModelGrpcService._get_grpc_training_session, response.sessions))
        )

    @exception_handler
    @request_response_logging()
    @jwt_authorization
    async def StartGridSearch(
            self,
            request: model_pb2.StartGridSearchRequest,
            context
    ) -> model_pb2.StartGridSearchResponse:
        start_grid_search_request = StartGridSearchRequestModel(
            model_id=request.model_id,
            from_=request.from_.ToDatetime(),
            to=request.to.ToDatetime(),
            buy_thresholds=ModelGrpcService._grpc_range_to_linspace(request.buy_thresholds),
            sell_thresholds=ModelGrpcService._grpc_range_to_linspace(request.sell_thresholds),
            initial_balance=request.initial_balance,
        )
        started_grid_search_id = await self.model_service.start_grid_search(start_grid_search_request)
        return model_pb2.StartGridSearchResponse(grid_search_id=started_grid_search_id)

    @exception_handler
    @request_response_logging()
    @jwt_authorization
    async def GetGridSearch(
            self,
            request: model_pb2.GetGridSearchRequest,
            context
    ) -> model_pb2.GetGridSearchResponse:
        grid_search = await self.model_service.get_grid_search(request.grid_search_id)
        return model_pb2.GetGridSearchResponse(
            status=ModelGrpcService._get_grpc_grid_search_status(grid_search.status),
            result=ModelGrpcService._get_grpc_grid_search_result(grid_search.result),
            created_at=grid_search.created_at,
            started_at=grid_search.started_at,
            finished_at=grid_search.finished_at,
            period_from=grid_search.period_from,
            period_to=grid_search.period_to,
        )

    @staticmethod
    def _get_grpc_grid_search_result(domain_grid_search_result: GridSearchResultModel) -> model_pb2.GridSearchResult:
        return model_pb2.GridSearchResult(
            best_buy_threshold=domain_grid_search_result.best_buy_threshold,
            best_sell_threshold=domain_grid_search_result.best_sell_threshold,
            final_portfolio_value=domain_grid_search_result.final_portfolio_value,
        )

    @staticmethod
    def _get_grpc_grid_search_status(domain_grid_search_status: GridSearchStatusModel) -> model_pb2.GridSearchStatus:
        match domain_grid_search_status:
            case GridSearchStatusModel.PENDING:     return model_pb2.GridSearchStatus.GridSearchStatus_Pending
            case GridSearchStatusModel.RUNNING:     return model_pb2.GridSearchStatus.GridSearchStatus_Running
            case GridSearchStatusModel.COMPLETED:   return model_pb2.GridSearchStatus.GridSearchStatus_Completed
            case GridSearchStatusModel.FAILED:      return model_pb2.GridSearchStatus.GridSearchStatus_Failed
            case GridSearchStatusModel.CANCELLED:   return model_pb2.GridSearchStatus.GridSearchStatus_Cancelled
        return model_pb2.GridSearchStatus.GridSearchStatus_Unknown

    @staticmethod
    def _grpc_range_to_linspace(grpc_range: model_pb2.Range) -> npt.NDArray[float]:
        return np.linspace(grpc_range.start, grpc_range.stop, grpc_range.number_of_points)

    @staticmethod
    def _get_ml_model_info_from_model(model_info: ShortModelInfoModel) -> model_pb2.ShortModelInfo:
        return model_pb2.ShortModelInfo(
            id=model_info.id,
            instrument_id=model_info.instrument_id,
            name=model_info.name,
            type=model_info.model_type,
            created_at=model_info.created_at,
        )

    @staticmethod
    def _get_grpc_execution_status(domain_execution_status: ExecutionStatusModel) -> model_pb2.ExecutionStatus:
        match domain_execution_status:
            case ExecutionStatusModel.UNKNOWN:      return model_pb2.ExecutionStatus.ExecutionStatus_Unknown
            case ExecutionStatusModel.PENDING:      return model_pb2.ExecutionStatus.ExecutionStatus_Pending
            case ExecutionStatusModel.FAILED:       return model_pb2.ExecutionStatus.ExecutionStatus_Failed
            case ExecutionStatusModel.RUNNING:      return model_pb2.ExecutionStatus.ExecutionStatus_Running
            case ExecutionStatusModel.COMPLETED:    return model_pb2.ExecutionStatus.ExecutionStatus_Completed

        return model_pb2.ExecutionStatus.ExecutionStatus_Unknown

    @staticmethod
    def _get_grpc_execution(domain_execution: ExecutionModel) -> model_pb2.ExecutionInfo:
        return model_pb2.ExecutionInfo(
            execution_id=domain_execution.id,
            status=ModelGrpcService._get_grpc_execution_status(domain_execution.status),
            started_at=domain_execution.started_at,
            finished_at=domain_execution.finished_at,
            deadline=domain_execution.deadline,
            max_budget=domain_execution.max_budget,
            current_spent=domain_execution.current_spent,
            shares_owned=domain_execution.shares_owned,
            user_info=ModelGrpcService._get_grpc_user_info(domain_execution.user_info),
            model_info=ModelGrpcService._get_ml_model_info_from_model(domain_execution.model_info),
        )

    @staticmethod
    def _get_grpc_training_session(domain_session: TrainingSessionModel) -> model_pb2.TrainingSession:
        return model_pb2.TrainingSession(
            id = domain_session.id,
            instrument_id = domain_session.instrument_id,
            status = ModelGrpcService._get_grpc_training_status(domain_session.status),
            started_at = domain_session.started_at,
            finished_at = domain_session.finished_at,
            train_period_start = domain_session.train_period_start,
            train_period_end = domain_session.train_period_end,
            model_name = domain_session.model_name,
            created_model_id = wrappers_pb2.Int64Value(value=domain_session.trained_model_id),
            model_kind = ModelGrpcService._get_grpc_model_kind(domain_session.model_kind),
            batch_size = domain_session.batch_size,
            learning_rate = domain_session.learning_rate,
            epochs = domain_session.epochs
        )

    @staticmethod
    def _get_grpc_model_kind(model_kind: ModelKindModel) -> model_pb2.ModelKind:
        message = model_pb2.ModelKind()
        match model_kind:
            case LstmModelKindModel():
                model_kind: LstmModelKindModel
                lstm_kind = model_pb2.LstmModelKind(
                    hidden_size=model_kind.hidden_size,
                    num_layers=model_kind.num_layers,
                    sequence_length=model_kind.sequence_length
                )
                message.lstm.CopyFrom(lstm_kind)
            case _:
                raise ValueError(f"Unable to map {model_kind} to proto ModelKind")
        message.candle_interval = ModelGrpcService._get_grpc_candle_interval(model_kind.candle_interval)
        return message

    @staticmethod
    def _get_grpc_training_status(domain_status: TrainingSessionStatusModel) -> model_pb2.TrainingSessionStatus:
        match domain_status:
            case TrainingSessionStatusModel.PENDING:    return model_pb2.TrainingSessionStatus.TrainingSessionStatus_Pending
            case TrainingSessionStatusModel.RUNNING:    return model_pb2.TrainingSessionStatus.TrainingSessionStatus_Running
            case TrainingSessionStatusModel.COMPLETED:  return model_pb2.TrainingSessionStatus.TrainingSessionStatus_Completed
            case TrainingSessionStatusModel.FAILED:     return model_pb2.TrainingSessionStatus.TrainingSessionStatus_Failed
            case TrainingSessionStatusModel.CANCELLED:  return model_pb2.TrainingSessionStatus.TrainingSessionStatus_Cancelled
        return model_pb2.TrainingSessionStatus.TrainingSessionStatus_Unknown

    @staticmethod
    def _get_grpc_user_info(user_info: UserInfoModel) -> model_pb2.UserInfo:
        return model_pb2.UserInfo(
            id=user_info.id,
            email=user_info.email,
        )

    @staticmethod
    def _get_domain_model_kind(model_kind: model_pb2.ModelKind) -> ModelKindModel:
        match model_kind.WhichOneof('kind'):
            case "lstm":
                lstm = model_kind.lstm
                return LstmModelKindModel(
                    hidden_size=lstm.hidden_size,
                    num_layers=lstm.num_layers,
                    sequence_length=lstm.sequence_length,
                    candle_interval=ModelGrpcService._get_domain_candle_interval(model_kind.candle_interval)
                )
            case _: raise ValueError(f"Model kind {model_kind.WhichOneof('kind')} is not supported")

    @staticmethod
    def _get_domain_candle_interval(interval: model_pb2.CandleInterval) -> CandleIntervalModel:
        match interval:
            case model_pb2.CandleInterval.CandleInterval_OneMinute:     return CandleIntervalModel.ONE_MINUTE
            case model_pb2.CandleInterval.CandleInterval_FiveMinutes:   return CandleIntervalModel.FIVE_MINUTES
            case model_pb2.CandleInterval.CandleInterval_ThirtyMinutes: return CandleIntervalModel.THIRTY_MINUTES
            case model_pb2.CandleInterval.CandleInterval_OneHour:       return CandleIntervalModel.ONE_HOUR
            case _: raise ValueError(f"CandleInterval {interval} is not supported")

    @staticmethod
    def _get_grpc_candle_interval(interval: CandleIntervalModel) -> model_pb2.CandleInterval:
        match interval:
            case CandleIntervalModel.ONE_MINUTE: return model_pb2.CandleInterval.CandleInterval_OneMinute
            case CandleIntervalModel.FIVE_MINUTES: return model_pb2.CandleInterval.CandleInterval_FiveMinutes
            case CandleIntervalModel.THIRTY_MINUTES: return model_pb2.CandleInterval.CandleInterval_ThirtyMinutes
            case CandleIntervalModel.ONE_HOUR: return model_pb2.CandleInterval.CandleInterval_OneHour
            case _: raise ValueError(f"CandleInterval {interval} is not supported")

    @staticmethod
    def _get_domain_training_session_status(training_status: model_pb2.TrainingSessionStatus) -> TrainingSessionStatusModel:
        match training_status:
            case model_pb2.TrainingSessionStatus.TrainingSessionStatus_Pending:     return TrainingSessionStatusModel.PENDING
            case model_pb2.TrainingSessionStatus.TrainingSessionStatus_Running:     return TrainingSessionStatusModel.RUNNING
            case model_pb2.TrainingSessionStatus.TrainingSessionStatus_Failed:      return TrainingSessionStatusModel.FAILED
            case model_pb2.TrainingSessionStatus.TrainingSessionStatus_Completed:   return TrainingSessionStatusModel.COMPLETED
            case model_pb2.TrainingSessionStatus.TrainingSessionStatus_Cancelled:   return TrainingSessionStatusModel.CANCELLED
        raise ValueError(f"Training session status {training_status} is not supported")
