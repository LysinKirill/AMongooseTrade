import json
from dataclasses import asdict
from datetime import datetime

from pydapper.commands import CommandsAsync

from app.domain.models.ml_model.configuration.pre_train import ModelKindModel
from dataAccess.interfaces.IPgConnectionProvider import IPgConnectionProvider
from dataAccess.interfaces.ITrainingSessionRepository import ITrainingSessionRepository, TrainingSessionId
from dataAccess.models.model.CandleInterval import CandleInterval
from dataAccess.models.model.ModelType import ModelType
from dataAccess.models.model.TrainingSessionRecord import TrainingSessionRecord
from dataAccess.models.model.TrainingSessionStatus import TrainingSessionStatus


class TrainingSessionRepository(ITrainingSessionRepository):
    def __init__(self, connection_provider: IPgConnectionProvider):
        self.connection_provider = connection_provider

    TRAINING_SESSION_FIELDS_FOR_SELECT = '''                    
            ts.id,
            ts.started_at,
            ts.finished_at,
            ts.train_period_start,
            ts.train_period_end,
            ts.status,
            ts.created_at,
            ts.model_name,
            ts.model_type,
            ts.config,
            ts.trained_model_id,
            ts.candle_interval,
            ts.instrument_id,
            ts.started_by_user_id,
            ts.batch_size,
            ts.learning_rate,
            ts.epochs'''

    async def create_training_session(
            self,
            instrument_id: str,
            model_name: str,
            model_type: ModelType,
            configuration: ModelKindModel,
            train_period_start: datetime,
            train_period_end: datetime,
            candle_interval: CandleInterval,
            started_by_user_id: int,
            batch_size: int,
            learning_rate: float,
            epochs: int
    ) -> TrainingSessionId:
        async with self.connection_provider.get_connection() as commands:
            commands: CommandsAsync

            config_dict = asdict(configuration) if configuration else None
            training_session_id_dict = await commands.query_first_or_default_async(
                '''
                INSERT INTO training_sessions (
                    train_period_start,
                    train_period_end,
                    status,
                    model_name,
                    model_type,
                    config,
                    candle_interval,
                    instrument_id,
                    started_by_user_id,
                    batch_size,
                    learning_rate,
                    epochs
                )
                VALUES
                (
                    ?train_period_start?,
                    ?train_period_end?,
                    ?status?,
                    ?model_name?,
                    ?model_type?,
                    ?config?,
                    ?candle_interval?,
                    ?instrument_id?,
                    ?started_by_user_id?,
                    ?batch_size?,
                    ?learning_rate?,
                    ?epochs?
                )
                RETURNING id;
                ''',
                param={
                    "train_period_start": train_period_start,
                    "train_period_end": train_period_end,
                    "status": TrainingSessionStatus.PENDING.value,
                    "model_name": model_name,
                    "model_type": model_type,
                    "config": json.dumps(config_dict) if config_dict else None,
                    "candle_interval": candle_interval.value,
                    "instrument_id": instrument_id,
                    "started_by_user_id": started_by_user_id,
                    "batch_size": batch_size,
                    "learning_rate": learning_rate,
                    "epochs": epochs
                },
                default=None
            )

            if not training_session_id_dict or not (training_session_id := training_session_id_dict['id']):
                raise ValueError(f"Failed to create execution")

            return training_session_id

    async def get_training_session(
            self,
            training_session_id: TrainingSessionId
    ) -> TrainingSessionRecord | None:
        async with self.connection_provider.get_connection() as commands:
            commands: CommandsAsync

            training_session = await commands.query_first_or_default_async(
                f'''
                SELECT
                {TrainingSessionRepository.TRAINING_SESSION_FIELDS_FOR_SELECT}
                FROM training_sessions ts
                WHERE ts.id = ?training_session_id?
                LIMIT 1;
                ''',
                param={"training_session_id": training_session_id},
                model=TrainingSessionRecord.from_query_row,
                default=None
            )

        return training_session

    async def get_training_sessions_by_status(
            self,
            status: TrainingSessionStatus
    ) -> list[TrainingSessionRecord]:
        async with self.connection_provider.get_connection() as commands:
            commands: CommandsAsync

            training_sessions = await commands.query_async(
                f'''
                SELECT
                {TrainingSessionRepository.TRAINING_SESSION_FIELDS_FOR_SELECT}
                FROM training_sessions ts
                WHERE status = ?status?;
                ''',
                param={"status": status.value},
                model=TrainingSessionRecord.from_query_row
            )

            return training_sessions

    async def update_training_session_status(
            self,
            training_session_id: TrainingSessionId,
            status: TrainingSessionStatus,
            started_at: datetime | None = None,
            finished_at: datetime | None = None,
            created_model_id: int | None = None
    ) -> bool:
        async with self.connection_provider.get_connection() as commands:
            commands: CommandsAsync

            affected_rows = await commands.execute_async(
                f'''
                UPDATE training_sessions ts
                SET 
                    status = ?status?,
                    started_at = COALESCE(?started_at?, ts.started_at),
                    finished_at = COALESCE(?finished_at?, ts.finished_at),
                    trained_model_id = COALESCE(?created_model_id?, ts.trained_model_id)
                WHERE ts.id = ?training_session_id?
                ''',
                param={
                    "training_session_id": training_session_id,
                    "status": status.value,
                    "started_at": started_at,
                    "finished_at": finished_at,
                    "created_model_id": created_model_id,
                }
            )

            return affected_rows != 0
