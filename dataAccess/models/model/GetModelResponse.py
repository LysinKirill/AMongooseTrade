from datetime import datetime
from torch.nn import Module
from dataclasses import dataclass
from typing import Any
from dataAccess.models.model.ModelType import ModelType


@dataclass(frozen=True)
class GetModelResponse:
    id: int
    instrument_id: str
    name: str
    model_type: ModelType
    model: Module
    config: Any | None
    created_at: datetime
