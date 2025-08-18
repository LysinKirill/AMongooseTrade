from dataclasses import dataclass
from datetime import datetime
from dataAccess.models.model.ModelType import ModelType


@dataclass(frozen=True)
class ModelInfo:
    id: int
    instrument_id: str
    name: str
    type: ModelType
    created_at: datetime
