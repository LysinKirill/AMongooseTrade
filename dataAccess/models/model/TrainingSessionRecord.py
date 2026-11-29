from dataclasses import dataclass
from datetime import datetime
from typing import Any

from dataAccess.models.model.CandleInterval import CandleInterval
from dataAccess.models.model.ModelType import ModelType
from dataAccess.models.model.TrainingSessionStatus import TrainingSessionStatus
from dataAccess.models.model.config.pre_train.PreTrainConfigRecord import PreTrainConfigRecord
from dataAccess.models.model.config.pre_train.GbdtPreTrainConfigRecord import GbdtPreTrainConfigRecord
from dataAccess.models.model.config.pre_train.LstmPreTrainConfigRecord import LstmPreTrainConfigRecord


@dataclass(frozen=True)
class TrainingSessionRecord:
    id: int
    instrument_id: str
    status: TrainingSessionStatus
    started_at: datetime | None
    finished_at: datetime | None
    train_period_start: datetime
    train_period_end: datetime
    model_name: str
    model_type: ModelType
    config: PreTrainConfigRecord | None
    trained_model_id: int | None
    created_at: datetime
    started_by_user_id: int
    batch_size: int
    learning_rate: float
    epochs: int

    @classmethod
    def from_query_row(
            cls,
            id: int,
            instrument_id: str,
            status: TrainingSessionStatus,
            started_at: datetime | None,
            finished_at: datetime | None,
            train_period_start: datetime,
            train_period_end: datetime,
            model_name: str,
            model_type: str,
            config: dict[str, Any],
            trained_model_id: int | None,
            created_at: datetime,
            started_by_user_id: int,
            batch_size: int,
            learning_rate: float,
            epochs: int,
            candle_interval: CandleInterval
    ):
        config['candle_interval'] = candle_interval
        config_cls = TrainingSessionRecord._get_config_class(ModelType(model_type))
        model_config = config_cls.from_query_row(config)

        return cls(
            id=id,
            instrument_id=instrument_id,
            status=status,
            started_at=started_at,
            finished_at=finished_at,
            train_period_start=train_period_start,
            train_period_end=train_period_end,
            model_name=model_name,
            model_type=ModelType(model_type),
            config=model_config,
            trained_model_id=trained_model_id,
            created_at=created_at,
            started_by_user_id=started_by_user_id,
            batch_size=batch_size,
            learning_rate=learning_rate,
            epochs=epochs
        )

    @staticmethod
    def _get_config_class(model_type: ModelType) -> type[PreTrainConfigRecord]:
        match model_type:
            case ModelType.LSTM: return LstmPreTrainConfigRecord
            case ModelType.GBDT: return GbdtPreTrainConfigRecord

        raise ValueError(f"Unknown model type ({model_type}) encountered while parsing DB record")
