from dataclasses import dataclass
from datetime import datetime

from torch.nn import Module

from dataAccess.models.model.ModelType import ModelType
from dataAccess.models.model.config.post_train import PostTrainConfigRecord
from ml.module.GbdtStockModel import GbdtStockModel


@dataclass(frozen=True)
class GetModelResponse:
    id: int
    instrument_id: str
    name: str
    model_type: ModelType
    # LSTM: torch Module; GBDT: GbdtStockModel wrapper
    model: Module | GbdtStockModel
    config: PostTrainConfigRecord
    created_at: datetime
