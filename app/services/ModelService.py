from typing import Any
from app.domain.exceptions.model.ModelKindResolveFailedException import ModelKindResolveFailedException
from app.domain.exceptions.model.TrainingSessionNotFoundException import TrainingSessionNotFoundException
from app.domain.exceptions.validation.ValidationErrorCode import ValidationErrorCode
from app.domain.exceptions.validation.ValidationException import ValidationException
from app.domain.models.ml_model.CandleIntervalModel import CandleIntervalModel
from app.domain.models.ml_model.ShortModelInfoModel import ShortModelInfoModel
from app.domain.models.ml_model.TrainingSessionModel import TrainingSessionModel
from app.domain.models.ml_model.TrainingSessionStatusModel import TrainingSessionStatusModel
from app.domain.models.ml_model.model_kind import ModelKindModel
from app.domain.models.ml_model.model_kind.LstmModelKindModel import LstmModelKindModel
from app.domain.models.ml_model.requests.StartTrainingRequestModel import StartTrainingRequestModel
from app.domain.models.ml_model.responses.GetAllModelsInfoResponseModel import GetAllModelsInfoResponseModel
from app.domain.models.ml_model.responses.GetModelResponseModel import GetModelResponseModel
from app.domain.models.ml_model.responses.GetTrainingSessionsByStatusResponseModel import \
    GetTrainingSessionsByStatusResponseModel
from app.domain.services.IModelService import IModelService, TrainingSessionId
from dataAccess.interfaces.IModelRepository import IModelRepository
from dataAccess.interfaces.ITrainingSessionRepository import ITrainingSessionRepository
from dataAccess.models.model.CandleInterval import CandleInterval
from dataAccess.models.model.ModelType import ModelType
from dataAccess.models.model.ShortModelInfo import ShortModelInfo
from dataAccess.models.model.TrainingSessionRecord import TrainingSessionRecord
from dataAccess.models.model.TrainingSessionStatus import TrainingSessionStatus
from dataAccess.models.model.config import ConfigRecord
from dataAccess.models.model.config.LstmConfigRecord import LstmConfigRecord
from ml.oneMinute.LSTM.configuration.LstmConfiguration import LstmConfiguration


class ModelService(IModelService):
    def __init__(
        self,
        model_repository: IModelRepository,
        training_session_repository: ITrainingSessionRepository
    ):
        self.model_repository = model_repository
        self.training_session_repository = training_session_repository

    async def get_model(self, model_id: int) -> GetModelResponseModel:
        model = await self.model_repository.get_model(model_id)
        return GetModelResponseModel(
            id=model.id,
            instrument_id=model.instrument_id,
            name=model.name,
            model_type=model.model_type,
            created_at=model.created_at,
        )

    async def get_all_models_info(self) -> GetAllModelsInfoResponseModel:
        response = await self.model_repository.get_all_models_info()
        return GetAllModelsInfoResponseModel(models=list(map(ModelService._get_domain_model, response.models)))

    async def start_training_session(self, request: StartTrainingRequestModel) -> TrainingSessionId:
        if request.train_period_start >= request.train_period_end:
            raise ValidationException(ValidationErrorCode.StartTimestampShouldPrecedeEnd, "Train period start must be before the end of training period")
        if len(request.model_name) <= 0:
            raise ValidationException(ValidationErrorCode.MinimumLengthNotReached, "Model name cannot be empty")

        training_session_id = await self.training_session_repository.create_training_session(
            instrument_id=request.instrument_id,
            model_name=request.model_name,
            model_type=ModelService._get_model_type_from_model_kind(request.model_kind),
            configuration=ModelService._get_config_from_model_kind(request.model_kind),
            train_period_start=request.train_period_start,
            train_period_end=request.train_period_end,
            candle_interval=request.candle_interval
        )
        return training_session_id

    async def get_training_session(self, training_session_id: TrainingSessionId) -> TrainingSessionModel:
        training_session = await self.training_session_repository.get_training_session(training_session_id)
        if training_session is None:
            raise TrainingSessionNotFoundException(training_session_id, "PostgreSQL training_sessions table")

        return ModelService._get_domain_training_session(training_session)

    async def get_training_sessions_by_status(self, status: TrainingSessionStatusModel) -> GetTrainingSessionsByStatusResponseModel:
        training_sessions_in_status = await self.training_session_repository.get_training_sessions_by_status(
            status=ModelService._get_db_training_session_status(status)
        )
        return GetTrainingSessionsByStatusResponseModel(
            sessions=list(map(ModelService._get_domain_training_session, training_sessions_in_status))
        )

    async def update_training_session_status(
            self,
            training_session_id: TrainingSessionId,
            new_status: TrainingSessionStatusModel
    ) -> None:
        status_update_success = await self.training_session_repository.update_training_session_status(
            training_session_id=training_session_id,
            status=ModelService._get_db_training_session_status(new_status)
        )

        if status_update_success:
            return

        raise TrainingSessionNotFoundException(training_session_id, "PostgreSQL training_sessions table")

    @staticmethod
    def _get_domain_model(model: ShortModelInfo) -> ShortModelInfoModel:
        return ShortModelInfoModel(
            id=model.id,
            instrument_id=model.instrument_id,
            name=model.name,
            model_type=model.model_type,
            created_at=model.created_at,
        )

    @staticmethod
    def _get_domain_training_session(db_session: TrainingSessionRecord) -> TrainingSessionModel:
        if db_session.config is None:
            raise ModelKindResolveFailedException(
                resolve_failure_reason=f"Model config not found in PostgreSQL for training session with id = {db_session.id}"
            )

        return TrainingSessionModel(
            id=db_session.id,
            instrument_id=db_session.instrument_id,
            status=ModelService._get_domain_training_status(db_session.status),
            started_at=db_session.started_at,
            finished_at=db_session.finished_at,
            train_period_start=db_session.train_period_start,
            train_period_end=db_session.train_period_end,
            model_name=db_session.model_name,
            model_kind=ModelService._get_model_kind_from_config(db_session.config),
            trained_model_id=db_session.trained_model_id,
            candle_interval=ModelService._get_domain_candle_interval(db_session.candle_interval)
        )

    @staticmethod
    def _get_model_kind_from_config(config: ConfigRecord) -> ModelKindModel:
        match config:
            case LstmConfigRecord():
                config: LstmConfigRecord
                return LstmModelKindModel(
                    hidden_size=config.hidden_layer_size,
                    num_layers=config.num_layers,
                )
            case _: raise ModelKindResolveFailedException(
                resolve_failure_reason=f"Unable to resolve model kind for config: {config}"
            )

    @staticmethod
    def _get_model_type_from_model_kind(model_kind: ModelKindModel) -> ModelType:
        match model_kind:
            case LstmModelKindModel(): return ModelType.LSTM
            case _: raise ValueError(f"Unknown model kind: {model_kind.__name__}")

    @staticmethod
    def _get_config_from_model_kind(model_kind: ModelKindModel) -> Any | None:
        match model_kind:
            case LstmModelKindModel():
                model_kind: LstmModelKindModel
                return LstmConfiguration(
                    input_size=1,
                    hidden_layer_size=model_kind.hidden_size,
                    num_layers=model_kind.num_layers,
                    output_size=1,
                    dropout=0.0
                )
            case _: raise ValueError(f"Unknown model kind: {model_kind.__name__}")

    @staticmethod
    def _get_domain_training_status(db_status: TrainingSessionStatus) -> TrainingSessionStatusModel:
        match db_status:
            case TrainingSessionStatus.PENDING:   return TrainingSessionStatusModel.PENDING
            case TrainingSessionStatus.RUNNING:   return TrainingSessionStatusModel.RUNNING
            case TrainingSessionStatus.COMPLETED: return TrainingSessionStatusModel.COMPLETED
            case TrainingSessionStatus.FAILED:    return TrainingSessionStatusModel.FAILED
            case TrainingSessionStatus.CANCELLED: return TrainingSessionStatusModel.CANCELLED
            case _: raise ValueError(f"Training session status {db_status} is not recognized")

    @staticmethod
    def _get_domain_candle_interval(db_candle_interval: CandleInterval) -> CandleIntervalModel:
        match db_candle_interval:
            case CandleInterval.ONE_MINUTE:     return  CandleIntervalModel.ONE_MINUTE
            case CandleInterval.FIVE_MINUTES:   return  CandleIntervalModel.FIVE_MINUTES
            case CandleInterval.THIRTY_MINUTES: return  CandleIntervalModel.THIRTY_MINUTES
            case CandleInterval.ONE_HOUR:       return  CandleIntervalModel.ONE_HOUR
            case CandleInterval.ONE_DAY:        return  CandleIntervalModel.ONE_DAY
            case _: raise ValueError(f"Candle interval {db_candle_interval} is not recognized")

    @staticmethod
    def _get_db_training_session_status(domain_status: TrainingSessionStatusModel) -> TrainingSessionStatus:
        match domain_status:
            case TrainingSessionStatusModel.PENDING:   return TrainingSessionStatus.PENDING
            case TrainingSessionStatusModel.RUNNING:   return TrainingSessionStatus.RUNNING
            case TrainingSessionStatusModel.COMPLETED: return TrainingSessionStatus.COMPLETED
            case TrainingSessionStatusModel.FAILED:    return TrainingSessionStatus.FAILED
            case TrainingSessionStatusModel.CANCELLED: return TrainingSessionStatus.CANCELLED
            case _: raise ValueError(f"Training session status {domain_status} is not recognized")
