import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from app.domain.exceptions.model.ModelKindResolveFailedException import ModelKindResolveFailedException
from app.domain.exceptions.model.TrainingSessionNotFoundException import TrainingSessionNotFoundException
from app.domain.exceptions.user.UserNotFoundException import UserNotFoundException
from app.domain.exceptions.validation.ValidationErrorCode import ValidationErrorCode
from app.domain.exceptions.validation.ValidationException import ValidationException
from app.domain.models.ml_model.CandleIntervalModel import CandleIntervalModel
from app.domain.models.ml_model.ShortModelInfoModel import ShortModelInfoModel
from app.domain.models.ml_model.TrainingResultModel import TrainingResultModel
from app.domain.models.ml_model.TrainingSessionModel import TrainingSessionModel
from app.domain.models.ml_model.TrainingSessionStatusModel import TrainingSessionStatusModel
from app.domain.models.ml_model.configuration.pre_train import ModelKindModel
from app.domain.models.ml_model.configuration.pre_train.GbdtModelKindModel import GbdtModelKindModel
from app.domain.models.ml_model.configuration.pre_train.LstmModelKindModel import LstmModelKindModel
from app.domain.models.ml_model.requests.StartTrainingRequestModel import StartTrainingRequestModel
from app.domain.models.ml_model.responses.GetAllModelsInfoResponseModel import GetAllModelsInfoResponseModel
from app.domain.models.ml_model.responses.GetModelResponseModel import GetModelResponseModel
from app.domain.models.ml_model.responses.GetTrainingSessionsByStatusResponseModel import \
    GetTrainingSessionsByStatusResponseModel
from app.domain.services.IClaimValuesService import IClaimValuesService
from app.domain.services.IModelService import IModelService, TrainingSessionId, TrainingTask
from dataAccess.interfaces.IModelRepository import IModelRepository
from dataAccess.interfaces.ITrainingSessionRepository import ITrainingSessionRepository
from dataAccess.interfaces.IUserRepository import IUserRepository
from dataAccess.models.model.CandleInterval import CandleInterval
from dataAccess.models.model.ModelType import ModelType
from dataAccess.models.model.ShortModelInfo import ShortModelInfo
from dataAccess.models.model.TrainingSessionRecord import TrainingSessionRecord
from dataAccess.models.model.TrainingSessionStatus import TrainingSessionStatus
from dataAccess.models.model.config.pre_train import PreTrainConfigRecord
from dataAccess.models.model.config.pre_train.GbdtPreTrainConfigRecord import GbdtPreTrainConfigRecord
from dataAccess.models.model.config.pre_train.LstmPreTrainConfigRecord import LstmPreTrainConfigRecord
from ml.oneMinute.LSTM.configuration.TrainingConfiguration import TrainingConfiguration
from ml.oneMinute.LSTM.training.train import \
    train_model as train_model_func  # TODO: absolute atrocity of an import: training function should either be generalized or be deduced based on model kind
from ml.training.TrainingPipeline import TrainingPipeline
from ml.training.TrainingPipelineV2 import TrainingPipelineV2, V2TrainingConfig


class ModelService(IModelService):
    def __init__(
        self,
        model_repository: IModelRepository,
        training_session_repository: ITrainingSessionRepository,
        user_repository: IUserRepository,
        claim_values_service: IClaimValuesService,
        max_concurrent_training_sessions: int = 3
    ):
        self.model_repository = model_repository
        self.training_session_repository = training_session_repository
        self.user_repository = user_repository
        self.claim_values_service = claim_values_service
        self.logger = logging.getLogger(__class__.__name__)
        self.executor = ThreadPoolExecutor(max_workers=max_concurrent_training_sessions)

    async def get_model(self, model_id: int) -> GetModelResponseModel:
        model = await self.model_repository.get_short_model_info(model_id)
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

        user_email = await self.claim_values_service.get_email()
        user = await self.user_repository.get_user_by_email(user_email)
        if user is None:
            raise UserNotFoundException("PostgreSQL user not found", user_email=user_email)

        training_session_id = await self.training_session_repository.create_training_session(
            instrument_id=request.instrument_id,
            model_name=request.model_name,
            model_type=ModelService._get_model_type_from_model_kind(request.model_kind),
            configuration=request.model_kind,
            train_period_start=request.train_period_start,
            train_period_end=request.train_period_end,
            candle_interval=request.model_kind.candle_interval,
            started_by_user_id=user.id,
            batch_size=request.batch_size,
            learning_rate=request.learning_rate,
            epochs=request.epochs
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

    async def update_training_session(
            self,
            training_session_id: TrainingSessionId,
            new_status: TrainingSessionStatusModel,
            started_at: datetime | None = None,
            finished_at: datetime | None = None,
            created_model_id: int | None = None
    ) -> None:
        status_update_success = await self.training_session_repository.update_training_session_status(
            training_session_id=training_session_id,
            status=ModelService._get_db_training_session_status(new_status),
            started_at=started_at,
            finished_at=finished_at,
            created_model_id=created_model_id,
        )

        if status_update_success:
            return

        raise TrainingSessionNotFoundException(training_session_id, "PostgreSQL training_sessions table")

    async def train_model(self, training_session_id: TrainingSessionId) -> TrainingTask:
        session = await self.training_session_repository.get_training_session(training_session_id=training_session_id)
        if session is None:
            raise TrainingSessionNotFoundException(training_session_id, "PostgreSQL training_sessions table")

        model_kind = ModelService._get_model_kind_from_pretrain_config(session.config)
        training_configuration = ModelService._get_training_configuration(ModelService._get_domain_training_session(session))

        #TODO: we can optimise this method by performing only a single call to db and returning full user info with training session info
        user = await self.user_repository.get_user_by_id(session.started_by_user_id)
        if user is None:
            raise UserNotFoundException("PostgreSQL user not found", user_id=session.started_by_user_id)

        if isinstance(model_kind, GbdtModelKindModel):
            # v2: candles from DB, triple-barrier labels, walk-forward, CatBoost
            pipeline = TrainingPipelineV2(
                config=V2TrainingConfig(
                    instrument_id=session.instrument_id,
                    model_name=session.model_name,
                    train_period_start_utc=session.train_period_start,
                    train_period_end_utc=session.train_period_end,
                ),
                model_kind=model_kind,
            )
        else:
            pipeline = TrainingPipeline(
                training_configuration=training_configuration,
                model_kind=model_kind,
                training_func=train_model_func,
                invest_api_key=user.invest_api_key,
                model_name=session.model_name,
            )

        thread_future = self.executor.submit(
            self._run_pipeline_in_thread,
            pipeline,
            training_session_id
        )

        return asyncio.wrap_future(thread_future)

    def _run_pipeline_in_thread(self, pipeline: TrainingPipeline, session_id: TrainingSessionId) -> TrainingResultModel:
        """
        Run the training pipeline in a separate thread.
        """
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self.training_session_repository.update_training_session_status(
                training_session_id=session_id,
                status=TrainingSessionStatus.RUNNING,
                started_at=datetime.now(timezone.utc)
            ))

            result = loop.run_until_complete(pipeline.run_pipeline())

            loop.run_until_complete(self.training_session_repository.update_training_session_status(
                training_session_id=session_id,
                status=TrainingSessionStatus.COMPLETED,
                finished_at=datetime.now(timezone.utc),
                created_model_id=pipeline.created_model_id,
            ))
            return result
        except Exception:
            loop.run_until_complete(self.training_session_repository.update_training_session_status(
                training_session_id=session_id,
                status=TrainingSessionStatus.FAILED,
                finished_at=datetime.now(timezone.utc),
            ))
            raise
        finally:
            if loop and not loop.is_closed():
                loop.close()

    @staticmethod
    def _get_training_configuration(
            session: TrainingSessionModel
    ) -> TrainingConfiguration: #TODO: should be a general configuration class. Is there a need for separate class considering there is a one to one mapping?
        return TrainingConfiguration(
            instrument_id=session.instrument_id,
            train_period_start_utc=session.train_period_start,
            train_period_end_utc=session.train_period_end,
            batch_size=session.batch_size,
            epochs=session.epochs,
            learning_rate=session.learning_rate,
        )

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
            model_kind=ModelService._get_model_kind_from_pretrain_config(db_session.config),
            trained_model_id=db_session.trained_model_id,
            started_by_user_id=db_session.started_by_user_id,
            epochs=db_session.epochs,
            learning_rate=db_session.learning_rate,
            batch_size=db_session.batch_size
        )

    @staticmethod
    def _get_model_kind_from_pretrain_config(config: PreTrainConfigRecord) -> ModelKindModel:
        match config:
            case LstmPreTrainConfigRecord():
                config: LstmPreTrainConfigRecord
                return LstmModelKindModel(
                    hidden_size=config.hidden_size,
                    num_layers=config.num_layers,
                    sequence_length=config.sequence_length,
                    candle_interval=ModelService._get_domain_candle_interval(config.candle_interval),
                )
            case GbdtPreTrainConfigRecord():
                config: GbdtPreTrainConfigRecord
                return GbdtModelKindModel(
                    depth=config.depth,
                    learning_rate=config.learning_rate,
                    iterations=config.iterations,
                    l2_leaf_reg=config.l2_leaf_reg,
                    candle_interval=ModelService._get_domain_candle_interval(config.candle_interval),
                )
            case _: raise ModelKindResolveFailedException(
                resolve_failure_reason=f"Unable to resolve model kind for config: {config}"
            )

    @staticmethod
    def _get_model_type_from_model_kind(model_kind: ModelKindModel) -> ModelType:
        match model_kind:
            case LstmModelKindModel(): return ModelType.LSTM
            case GbdtModelKindModel(): return ModelType.GBDT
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
