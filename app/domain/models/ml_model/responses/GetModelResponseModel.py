from dataclasses import dataclass
from datetime import datetime

#TODO: update model to user ModelKind
@dataclass(frozen=True)
class GetModelResponseModel:
    id: int
    instrument_id: str
    name: str
    model_type: str
    created_at: datetime
